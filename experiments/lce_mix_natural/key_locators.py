# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resume the locator-table phase of the LCE decontamination key build."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import defaultdict
from functools import lru_cache

import pyarrow as pa
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from marin.datakit.decon import (
    ITEMS_SUBDIR,
    KEYS_FILENAME,
    LOCATORS_FILENAME,
    WINDOW,
    DeconKeys,
    locator_table_for_items,
)
from marin.datakit.decon_keys import text_stream
from marin.datakit.decon_tables import parquet_files, read_table, write_table
from rigging.filesystem.atomic import atomic_rename
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset
from zephyr.runners import InlineRunner

from experiments.lce_mix_natural.decon_caches import KEYS_ROOT, RECOVERED_KEYS_ROOT, save_keys
from experiments.lce_mix_natural.mix import ITEMS_DIR

logger = logging.getLogger(__name__)
ITEM_COLUMNS = ["id", "eval", "question", "choices", "passage"]
LOCATOR_BATCH_ROWS = 64
LOCATOR_WORKER = ResourceConfig(cpu=2, ram="24g", disk="16g")
Bounds = dict[str, tuple[int, str, str]]


def merge_bounds(target: Bounds, source: Bounds) -> None:
    """Merge exact shared prefixes and suffixes of normalized questions, grouped by eval."""
    for name, (count, prefix, suffix) in source.items():
        if name in target:
            old_count, old_prefix, old_suffix = target[name]
            prefix = os.path.commonprefix((old_prefix, prefix))
            suffix = os.path.commonprefix((old_suffix[::-1], suffix[::-1]))[::-1]
            count += old_count
        target[name] = (count, prefix, suffix)


def trim_questions(table: pa.Table, bounds: Bounds, width: int) -> pa.Table:
    """Apply the same eval-wide template bounds as the original locator builder."""
    trimmed = []
    for name, question in zip(table["eval"].to_pylist(), table["question"].to_pylist(), strict=True):
        count, prefix, suffix = bounds[name]
        low, high = len(prefix), len(question) - len(suffix)
        trimmed.append(question[low:high] if count > 1 and high - low >= width else question)
    column = table.schema.get_field_index("question")
    return table.set_column(column, "question", pa.array(trimmed, type=pa.string()))


@lru_cache(maxsize=1)
def keyed_rows(keys_path: str) -> tuple[pa.Table, dict[str, list[int]]]:
    """Load the already-chosen keys once per worker, with item-to-row lookup."""
    keys = read_table(keys_path, ["id", "kind", "key1_hash", "key1_offset"])
    positions: dict[str, list[int]] = defaultdict(list)
    for position, (item, key) in enumerate(zip(keys["id"].to_pylist(), keys["key1_hash"].to_pylist(), strict=True)):
        if key:
            positions[item].append(position)
    return keys, positions


def file_locators(task: tuple[str, str, str]) -> dict:
    """Build one eval file with durable batch markers and bounded memory."""
    items_path, keys_path, output = task
    root = prefix_join(output, os.path.basename(items_path))
    done = StoragePath(prefix_join(root, "complete.json"))
    if done.exists():
        return json.loads(done.read_text())
    keys, positions = keyed_rows(keys_path)
    bounds: Bounds = {}
    parts = []
    with StoragePath(items_path).open("rb") as handle:
        source = pq.ParquetFile(handle)
        for i, batch in enumerate(source.iter_batches(batch_size=LOCATOR_BATCH_ROWS, columns=ITEM_COLUMNS)):
            part = prefix_join(root, f"part-{i:06d}.parquet")
            marker = StoragePath(prefix_join(root, f"part-{i:06d}.json"))
            if marker.exists():
                metadata = json.loads(marker.read_text())
            else:
                frame = batch.to_pandas()
                normalized = {row.id: text_stream(row.question) for row in frame.itertuples(index=False)}
                local: Bounds = {}
                groups: dict[str, list[str]] = defaultdict(list)
                for item, name in zip(frame["id"], frame["eval"], strict=True):
                    groups[name].append(normalized[item])
                for name, questions in groups.items():
                    local[name] = (
                        len(questions),
                        os.path.commonprefix(questions),
                        os.path.commonprefix([q[::-1] for q in questions])[::-1],
                    )
                selected = sorted(position for item in normalized for position in positions.get(item, []))
                if selected:
                    table = locator_table_for_items(keys.take(selected), frame, WINDOW, normalized)
                    marker.parent.mkdirs()
                    write_table(table, part)
                metadata = {"bounds": local, "rows": len(selected)}
                marker.parent.mkdirs()
                marker.write_text(json.dumps(metadata))
            merge_bounds(bounds, metadata["bounds"])
            if metadata["rows"]:
                parts.append(part)
    result = {"bounds": {name: list(value) for name, value in bounds.items()}, "parts": parts}
    done.parent.mkdirs()
    done.write_text(json.dumps(result))
    return result


def finalize_locators(max_workers: int) -> DeconKeys:
    """Reuse the finished rarity counts and keys, then reconstruct their complete locator table."""
    items = prefix_join(ITEMS_DIR, ITEMS_SUBDIR)
    keys_path = prefix_join(KEYS_ROOT, KEYS_FILENAME)
    keys, positions = keyed_rows(keys_path)
    if not positions:
        raise ValueError("the chosen decontamination key table has no populated keys")
    output = prefix_join(KEYS_ROOT, "locator-parts-v1")
    paths = parquet_files(items)
    tasks = [(path, keys_path, output) for path in paths]
    context = ZephyrContext(
        name="decon-locators", resources=LOCATOR_WORKER, max_workers=max_workers, stage_runner_factory=InlineRunner
    )
    results = context.execute(Dataset.from_list(tasks).map(file_locators)).results
    bounds: Bounds = {}
    for result in results:
        merge_bounds(bounds, result["bounds"])
    parts = sorted(path for result in results for path in result["parts"])
    locators_path = prefix_join(RECOVERED_KEYS_ROOT, LOCATORS_FILENAME)
    expected_rows = sum(len(indices) for indices in positions.values())
    seen_rows = 0
    with atomic_rename(locators_path) as temporary:
        with StoragePath(temporary).open("wb") as handle:
            schema = read_table(parts[0]).schema
            with pq.ParquetWriter(handle, schema, compression="zstd") as writer:
                for part in parts:
                    table = trim_questions(read_table(part), bounds, WINDOW)
                    writer.write_table(table)
                    seen_rows += table.num_rows
        if seen_rows != expected_rows:
            raise ValueError(f"expected {expected_rows} locator rows, wrote {seen_rows}")
    keys_info = DeconKeys(
        keys_path=keys_path,
        locators_path=locators_path,
        items_dir=items,
        width=WINDOW,
        counters={
            "streams": keys.num_rows,
            "keyed_items": len(positions),
            "locators": seen_rows,
            "reference_shards": len(StoragePath(prefix_join(KEYS_ROOT, "counts/*.npz")).glob()),
        },
    )
    save_keys(keys_info, RECOVERED_KEYS_ROOT)
    return keys_info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-workers", type=int, default=24)
    args = parser.parse_args()
    configure_coreweave_s3()
    logging.basicConfig(level=logging.INFO)
    print(finalize_locators(args.max_workers).model_dump_json())


if __name__ == "__main__":
    main()
