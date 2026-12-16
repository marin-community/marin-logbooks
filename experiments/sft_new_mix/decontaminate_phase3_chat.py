# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decontaminate the Phase 3 pooled-nmax chat cache while preserving both input_ids and assistant_masks."""

import argparse
import json
import logging
from collections.abc import Iterator

import numpy as np
from fray.types import ResourceConfig
from levanter.store.cache import CacheLedger, consolidate_shard_cache_ledgers, write_levanter_cache
from levanter.store.tree_store import TreeStore
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from experiments.sft_new_mix.decontaminate_1005 import read_drop_rows

logger = logging.getLogger(__name__)

DEFAULT_SOURCE_MANIFEST = "s3://marin-rno2a/marin/experiments/sftscale134/packed-snowball-v1/phase3-source-manifest.json"
DEFAULT_DROP_LIST = "s3://marin-rno2a/marin/experiments/sftscale134/packed-snowball-v1/contam-scan/drop_list.parquet"
DEFAULT_OUTPUT_CACHE = (
    "s3://marin-rno2a/marin/experiments/sftscale134/packed-snowball-v1/datakit/decontaminated-store-v2/"
    "sft/phase3-pooled-nmax"
)
DEFAULT_OUTPUT_MANIFEST = (
    "s3://marin-rno2a/marin/experiments/sftscale134/packed-snowball-v1/phase3-decontaminated-manifest-v2.json"
)
STORE_NAME = "phase3-pooled-nmax"
CHAT_EXEMPLAR = {
    "input_ids": np.zeros(0, dtype=np.int32),
    "assistant_masks": np.zeros(0, dtype=np.int32),
}
READ_ROWS = 64
WRITE_BATCH_ROWS = 256
SHARD_WORKER_RESOURCES = ResourceConfig(cpu=2, ram="16g", disk="5g")


def _kept_chat_rows(shard_path: str, dropped: frozenset[int]) -> Iterator[dict[str, np.ndarray]]:
    store = TreeStore.open(CHAT_EXEMPLAR, shard_path, mode="r", cache_metadata=True)
    kept = [row for row in range(len(store)) if row not in dropped]
    for start in range(0, len(kept), READ_ROWS):
        yield from store.get_batch_sync(kept[start : start + READ_ROWS])


def copy_chat_shard(task: dict) -> dict:
    """Copy one chat cache shard without dropped rows, preserving input_ids and assistant_masks."""
    configure_coreweave_s3()
    shard = task["shard"]
    source = task["source"]
    dest = task["dest"]
    dropped = frozenset(task["dropped"])
    written = write_levanter_cache(
        _kept_chat_rows(source, dropped),
        dest,
        metadata={},
        batch_size=WRITE_BATCH_ROWS,
    )
    if written["count"] == 0:
        raise ValueError(f"Every conversation of {source} is in the drop list")
    ledger = CacheLedger.load(dest)
    if "assistant_masks" not in ledger.field_counts:
        raise ValueError(f"Output shard {shard} missing assistant_masks in ledger")
    return {"shard": shard, "dest": dest, "rows": ledger.total_num_rows, "tokens": ledger.field_counts["input_ids"]}


def decontaminate_phase3(
    source_manifest_path: str,
    drop_list_path: str,
    output_cache_root: str,
    output_manifest_path: str,
    *,
    local: bool = False,
) -> dict:
    """Copy phase3-pooled-nmax without matched rows, preserving input_ids + assistant_masks."""
    source_manifest = json.loads(StoragePath(source_manifest_path).read_text())
    p3_src = source_manifest["stores"][STORE_NAME]["cache_path"]
    p3_src_train = prefix_join(p3_src, "train")
    src_ledger = CacheLedger.load(p3_src_train)

    drops_by_store = read_drop_rows(drop_list_path)
    store_drops = drops_by_store.get(STORE_NAME, {})
    total_dropped = sum(len(rows) for rows in store_drops.values())
    logger.info(
        "Phase 3 source %s has %d shards; dropping %d rows", p3_src_train, len(src_ledger.shard_rows), total_dropped
    )

    dest_train = prefix_join(output_cache_root, "train")
    tasks = [
        {
            "shard": shard,
            "source": prefix_join(p3_src_train, shard),
            "dest": prefix_join(dest_train, shard),
            "dropped": sorted(store_drops.get(shard, ())),
        }
        for shard in sorted(src_ledger.shard_rows)
    ]

    if local:
        results = [copy_chat_shard(t) for t in tasks]
    else:
        with ZephyrContext(
            max_workers=len(tasks),
            resources=SHARD_WORKER_RESOURCES,
            name="decontaminate-phase3-chat",
        ) as ctx:
            results = ctx.execute(Dataset.from_list(tasks).map(copy_chat_shard)).results

    consolidated = consolidate_shard_cache_ledgers([t["dest"] for t in tasks], dest_train, CHAT_EXEMPLAR)
    if "assistant_masks" not in consolidated.field_counts:
        raise ValueError("Consolidated Phase 3 ledger missing assistant_masks field_counts")
    if consolidated.field_counts["assistant_masks"] != consolidated.field_counts["input_ids"]:
        raise ValueError(
            f"assistant_masks count ({consolidated.field_counts['assistant_masks']}) != "
            f"input_ids count ({consolidated.field_counts['input_ids']})"
        )

    out_manifest = {
        "stores": {
            STORE_NAME: {
                **source_manifest["stores"][STORE_NAME],
                "cache_path": output_cache_root,
                "rows": consolidated.total_num_rows,
                "tokens": consolidated.field_counts["input_ids"],
                "dropped_rows": total_dropped,
            },
            "phase1-n31623": source_manifest["stores"]["phase1-n31623"],
        }
    }
    StoragePath(output_manifest_path).write_text(json.dumps(out_manifest, indent=2, sort_keys=True))
    logger.info(
        "Wrote %s: %d rows (%d dropped), %d input_ids tokens, %d assistant_masks entries",
        output_manifest_path,
        consolidated.total_num_rows,
        total_dropped,
        consolidated.field_counts["input_ids"],
        consolidated.field_counts["assistant_masks"],
    )
    return {"manifest": out_manifest, "shards": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--drop-list", default=DEFAULT_DROP_LIST)
    parser.add_argument("--output-cache", default=DEFAULT_OUTPUT_CACHE)
    parser.add_argument("--output-manifest", default=DEFAULT_OUTPUT_MANIFEST)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()

    configure_logging()
    configure_coreweave_s3()
    decontaminate_phase3(
        args.source_manifest,
        args.drop_list,
        args.output_cache,
        args.output_manifest,
        local=args.local,
    )


if __name__ == "__main__":
    main()
