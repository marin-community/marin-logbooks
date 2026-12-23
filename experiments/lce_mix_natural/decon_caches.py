# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decontaminate the LCE flat band caches against the sealed eval corpus: normalize, scan, score, mark, drop.

The caches the mix reads hold ``input_ids`` rows and no text, so this module supplies the two things
:mod:`marin.datakit.decon` needs from a source and cannot derive from token ids alone: a record reader
and a drop.

* Normalize: a cache shard is read through Levanter's ``TreeCache`` and each document's ids are decoded
  back to text with the Marin tokenizer. A key is matched on the stream of a text's letters and digits,
  and byte-level decoding keeps that stream, so the match means what it means on text parquet.
* Scan, score, mark: the library's stages unchanged. A record's id is its position in its shard, the
  same in the scan and in the mark, so the marks join back to the tokens without a text column.
* Drop: the cache is written again at its r4 path (:func:`experiments.lce_mix_natural.mix.r4_cache_dir`).
  A shard with no mark is copied as it is; a shard with a mark is rewritten without the contaminated
  documents. Nothing is truncated or resampled, so a cache's band membership does not change.

Subcommands. Each is one in-region BATCH job, and ``--slice i/n`` splits a component's shards across
jobs so no task approaches the per-task time cap:

- ``keys``: build the key table over reference shards of the named components.
- ``run``: scan, score, mark and drop one slice of one component, and write its hit report.
- ``finalize``: consolidate every r4 cache's shard ledger and merge the hit reports.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import logging
import os
from collections import Counter
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from fray.types import ResourceConfig
from levanter.store.cache import TreeCache, consolidate_shard_cache_ledgers, write_levanter_cache
from marin.datakit.decon import (
    ITEMS_SUBDIR,
    WINDOW,
    DeconKeys,
    build_keys,
    mark_source,
    scan_source,
    score_pairs,
)
from marin.datakit.decon_tables import read_table
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.filesystem.transfer import copy
from transformers import AutoTokenizer, PreTrainedTokenizer

from experiments.datakit.decontam.config import (
    CPU_SCORE_WORKERS,
    CUTOFF,
    FLAGGED_SAMPLE_SIZE,
    MODELS_VERSION,
    decon_models,
)
from experiments.lce_mix_natural.mix import (
    ITEMS_DIR,
    component_caches,
    r4_cache_dir,
)
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

DECON_ROOT = "s3://marin-us-east-02a/marin/lcemix/decon/2026.12.23-r4"
# The key table is counted over a bounded sample of each reference shard, so its counter files are
# keyed to that sample and live apart from any earlier full-shard attempt.
KEYS_ROOT = f"{DECON_ROOT}/keys-bounded"
REFERENCE_TOKENS = 200_000
CACHE_EXEMPLAR = {"input_ids": np.empty(0, dtype=np.int32)}
# Resources of one cache shard's task: it holds a decode window of about one million tokens.
SHARD_WORKER = ResourceConfig(cpu=2, ram="16g", disk="24g")
COPY_WORKER = ResourceConfig(cpu=1, ram="4g", disk="4g")
MARK_WORKER = ResourceConfig(cpu=2, ram="16g", disk="8g")
# Tokens decoded per read window; a long document is decoded whole within its window's list.
DECODE_WINDOW_TOKENS = 1_000_000
KEYS_PER_CACHE = 1
COMPONENTS = ("A", "B1", "B2", "C", "D")


def cache_key(cache_dir: str) -> str:
    """A stable directory name for one cache's decontamination artifacts."""
    relative = cache_dir.split("://", 1)[-1].split("/marin/", 1)[-1]
    return relative.rstrip("/").replace("/", "_").replace("@", "_")


def cache_shards(cache_dir: str, *, allow_empty: bool = False) -> list[str]:
    """The shard directories of a finished flat cache, in ledger order."""
    shards = sorted(str(entry) for entry in StoragePath(prefix_join(cache_dir, "part-*-of-*")).glob())
    if not shards and not allow_empty:
        raise FileNotFoundError(f"no shard directories under {cache_dir}")
    return shards


def shard_records(shard: str) -> int:
    """The number of documents in one shard directory."""
    field, _cache = _input_ids_field(shard)
    return int(field.num_rows)


def _input_ids_field(shard: str) -> tuple[Any, TreeCache]:
    """The ``input_ids`` jagged array of one shard directory, opened through its own ledger, and its cache."""
    cache = TreeCache.load(shard, CACHE_EXEMPLAR)
    return cache.store.tree["input_ids"], cache


def iter_documents(shard: str) -> Iterator[tuple[int, np.ndarray]]:
    """Each document of one shard as ``(row index, token ids)``, reading about a million tokens at a time."""
    field, cache = _input_ids_field(shard)
    rows = int(field.num_rows)
    if rows <= 0:
        return
    offsets = np.asarray(asyncio.run(cache.flat_field_document_offsets("input_ids", 0, rows)), dtype=np.int64)
    start = 0
    while start < rows:
        base = int(offsets[start])
        stop = int(np.searchsorted(offsets, base + DECODE_WINDOW_TOKENS, side="right")) - 1
        stop = min(max(stop, start + 1), rows)
        low, high = int(offsets[start]), int(offsets[stop])
        data = np.asarray(field.data[low:high].read().result())
        for row in range(start, stop):
            yield row, data[int(offsets[row]) - low : int(offsets[row + 1]) - low]
        start = stop


@functools.lru_cache(maxsize=1)
def decoder() -> PreTrainedTokenizer:
    """The Marin tokenizer, loaded once per worker process."""
    return AutoTokenizer.from_pretrained(marin_tokenizer)


def record_id(shard: str, row: int) -> str:
    """A record's id: its shard's name and its position in that shard."""
    return f"{os.path.basename(os.path.normpath(shard))}/{row:07d}"


def decoded_records(shard: str) -> Iterator[dict]:
    """A cache shard read as the ``{"id", "text"}`` records the scan expects."""
    tokenizer = decoder()
    for row, tokens in iter_documents(shard):
        yield {"id": record_id(shard, row), "text": tokenizer.decode(tokens.tolist(), skip_special_tokens=True)}


def id_records(shard: str) -> Iterator[dict]:
    """A cache shard's ids alone, for the mark stage, which never needs the text again."""
    for row in range(shard_records(shard)):
        yield {"id": record_id(shard, row)}


def reference_records(shard: str) -> Iterator[dict]:
    """The first ``REFERENCE_TOKENS`` tokens of a shard, for counting key rarity.

    A key's rarity only has to be estimated: a couple of hundred thousand tokens of each cache
    already tells a common window from a rare one, and counting a whole shard (tens of millions of
    tokens) both takes far longer than a preemption window and cannot resume inside the shard.
    """
    seen = 0
    encoder = decoder()
    for row, tokens in iter_documents(shard):
        if seen >= REFERENCE_TOKENS:
            return
        seen += len(tokens)
        yield {"id": record_id(shard, row), "text": encoder.decode(tokens.tolist(), skip_special_tokens=True)}


def keys_path(output: str) -> str:
    return prefix_join(output, "keys.json")


def save_keys(keys: DeconKeys, output: str) -> None:
    StoragePath(output).mkdirs()
    StoragePath(keys_path(output)).write_text(keys.model_dump_json())


def load_keys(output: str) -> DeconKeys:
    return DeconKeys.model_validate_json(StoragePath(keys_path(output)).read_text())


def build_component_keys(components: Sequence[str], output: str, *, max_workers: int) -> DeconKeys:
    """The key table, counted over ``KEYS_PER_CACHE`` evenly spaced reference shards of every cache."""
    items = prefix_join(ITEMS_DIR, ITEMS_SUBDIR)
    if not StoragePath(prefix_join(items, "*.parquet")).glob():
        raise FileNotFoundError(f"the decontamination item table is missing under {items}")
    reference: list[str] = []
    for cache_dir in component_caches(components):
        if not StoragePath(cache_dir).exists():
            logger.warning("no cache yet for the key reference set: %s", cache_dir)
            continue
        shards = cache_shards(cache_dir, allow_empty=True)
        if not shards:
            continue
        step = max(1, len(shards) // KEYS_PER_CACHE)
        reference += shards[::step][:KEYS_PER_CACHE]
    if not reference:
        raise FileNotFoundError("no reference shards: no cache of the named components exists")
    keys = build_keys(
        items_dir=items,
        reference_shards=reference,
        output_path=output,
        worker_resources=SHARD_WORKER,
        max_workers=max_workers,
        reader=reference_records,
    )
    save_keys(keys, output)
    return keys


def contaminated_rows(marks_dir: str) -> dict[str, list[str]]:
    """Each shard's contaminated record ids, read from the mark stage's attribute files."""
    found: dict[str, list[str]] = {}
    for path in sorted(str(entry) for entry in StoragePath(prefix_join(marks_dir, "*.parquet")).glob()):
        table = read_table(path, ["id", "contaminated", "matched_items", "max_score"])
        rows = table.to_pylist()
        hits = [row["id"] for row in rows if row["contaminated"]]
        if hits:
            found[os.path.basename(path)] = hits
    return found


def _target_of(r4_dir: str, shard: str) -> str:
    return prefix_join(r4_dir, os.path.basename(os.path.normpath(shard)))


def _deliver_shard(task: tuple[str, str, list[str]]) -> dict:
    """Copy one clean shard, or rewrite one shard without its contaminated documents."""
    shard, target, contaminated = task
    if StoragePath(prefix_join(target, "shard_ledger.json")).exists():
        return {"target": target, "skipped": True}
    dropped = set(contaminated)
    if not dropped:
        copy(shard, f"{os.path.dirname(target)}/", recursive=True)
        return {"target": target, "copied": True, "dropped": 0}
    names = [os.path.basename(os.path.normpath(shard))]
    kept = ({"input_ids": tokens} for row, tokens in iter_documents(shard) if record_id(names[0], row) not in dropped)
    written = write_levanter_cache(kept, target, metadata={})
    return {"target": target, "copied": False, "dropped": len(dropped), "written": written["count"]}


@functools.lru_cache(maxsize=8)
def _deliver_context(name: str, max_workers: int):
    from zephyr.context import ZephyrContext  # noqa: PLC0415  # a worker context per delivery

    return ZephyrContext(name=name, resources=COPY_WORKER, max_workers=max_workers)


def deliver_cache(
    cache_dir: str, shards: Sequence[str], hits: dict[str, list[str]], *, max_workers: int
) -> dict[str, int]:
    """Write every shard of *shards* at the cache's r4 path, dropping the marked documents."""
    from zephyr.dataset import Dataset  # noqa: PLC0415  # zephyr types are worker-side here

    target_dir = r4_cache_dir(cache_dir)
    tasks = [
        (shard, _target_of(target_dir, shard), hits.get(os.path.basename(os.path.normpath(shard)), []))
        for shard in shards
    ]
    context = _deliver_context(f"decon-drop-{cache_key(cache_dir)}", max_workers)
    outcome = context.execute(Dataset.from_list(tasks).map(_deliver_shard))
    written = [row for row in outcome.results]
    return {
        "shards": len(written),
        "rewritten": sum(1 for row in written if not row.get("copied") and not row.get("skipped")),
        "copied": sum(1 for row in written if row.get("copied")),
        "skipped": sum(1 for row in written if row.get("skipped")),
        "dropped": sum(int(row.get("dropped", 0)) for row in written),
    }


def decon_cache(
    cache_dir: str,
    shards: Sequence[str],
    keys: DeconKeys,
    *,
    max_workers: int,
    drop: bool,
) -> dict:
    """Scan, score, mark and (optionally) drop one cache over *shards*, returning its counts."""
    root = prefix_join(prefix_join(DECON_ROOT, "caches"), cache_key(cache_dir))
    scan = scan_source(
        shards=shards,
        keys=keys,
        output_path=prefix_join(root, "scan"),
        worker_resources=SHARD_WORKER,
        max_workers=max_workers,
        reader=decoded_records,
    )
    scores = score_pairs(
        scan=scan,
        keys=keys,
        scorer=decon_models(),
        score_workers=CPU_SCORE_WORKERS,
        output_path=prefix_join(root, "scan"),
    )
    pair_names = set(scan.pair_files)
    paired = [shard for shard in shards if os.path.basename(os.path.normpath(shard)) in pair_names]
    hits: dict[str, list[str]] = {}
    marks_dir = prefix_join(root, "mark")
    if paired:
        marks = mark_source(
            shards=paired,
            scores=scores,
            cutoff=CUTOFF,
            flagged_sample_size=FLAGGED_SAMPLE_SIZE,
            output_path=marks_dir,
            worker_resources=MARK_WORKER,
            max_workers=max_workers,
            reader=id_records,
        )
        hits = contaminated_rows(marks.main_output_dir)
    delivered = deliver_cache(cache_dir, shards, hits, max_workers=max_workers) if drop else {}
    return {
        "cache": cache_dir,
        "r4": r4_cache_dir(cache_dir),
        "shards": len(shards),
        "scan": scan.counters,
        "scored_pairs": scores.counters["decon/scored_pairs"],
        "contaminated_shards": len(hits),
        "contaminated_documents": sum(len(rows) for rows in hits.values()),
        "delivered": delivered,
    }


def run_component(
    component: str,
    *,
    slice_index: int,
    slice_count: int,
    max_workers: int,
    drop: bool,
    caches: Sequence[str] | None = None,
) -> dict:
    """One job's share of one component: its slice of every cache's shards."""
    keys = load_keys(KEYS_ROOT)
    report: dict[str, Any] = {"component": component, "slice": [slice_index, slice_count], "caches": {}}
    selected = list(caches) if caches else component_caches((component,))
    for cache_dir in selected:
        if not StoragePath(cache_dir).exists():
            logger.warning("cache missing, recorded as such: %s", cache_dir)
            report["caches"][cache_key(cache_dir)] = {"cache": cache_dir, "missing": True}
            continue
        found = cache_shards(cache_dir, allow_empty=True)
        if not found:
            logger.info("%s holds no documents; its r4 copy is an empty ledger", cache_dir)
            report["caches"][cache_key(cache_dir)] = {"cache": cache_dir, "empty": True}
            continue
        mine = [shard for position, shard in enumerate(found) if position % slice_count == slice_index]
        if not mine:
            continue
        logger.info("%s: %d of %d shards", cache_dir, len(mine), len(found))
        report["caches"][cache_key(cache_dir)] = decon_cache(cache_dir, mine, keys, max_workers=max_workers, drop=drop)
    write_report(report, prefix_join(prefix_join(DECON_ROOT, "reports"), f"{component}-{slice_index}-of-{slice_count}"))
    return report


def write_report(report: dict, directory: str) -> None:
    StoragePath(directory).mkdirs()
    StoragePath(prefix_join(directory, "report.json")).write_text(json.dumps(report, indent=1))


def finalize_component(component: str) -> dict:
    """Consolidate each r4 cache's ledger and merge the component's slice reports."""
    merged: dict[str, Any] = {"component": component, "caches": {}}
    reports = sorted(
        str(entry) for entry in StoragePath(prefix_join(prefix_join(DECON_ROOT, "reports"), f"{component}-*")).glob()
    )
    parts = [json.loads(StoragePath(prefix_join(path, "report.json")).read_text()) for path in reports]
    # A cache a later run scanned is real even if an earlier run reported it missing.
    for part in parts:
        for name, row in part["caches"].items():
            if row.get("missing"):
                merged["caches"].setdefault(name, {"cache": row["cache"], "missing": True})
    for part in parts:
        for name, row in part["caches"].items():
            if row.get("missing"):
                continue
            entry = merged["caches"].setdefault(
                name,
                {
                    "cache": row["cache"],
                    "shards": 0,
                    "documents": 0,
                    "shards_with_hits": 0,
                    "scan": Counter(),
                    "delivered": Counter(),
                },
            )
            entry.pop("missing", None)
            if row.get("empty"):
                entry["empty"] = True
                continue
            entry["shards"] += row["shards"]
            entry["shards_with_hits"] += row["contaminated_shards"]
            entry["documents"] += row["contaminated_documents"]
            entry["scan"].update(row["scan"])
            entry["delivered"].update(row["delivered"] if isinstance(row["delivered"], dict) else {})
    for entry in merged["caches"].values():
        if entry.get("missing"):
            continue
        target = r4_cache_dir(entry["cache"])
        shards = cache_shards(target, allow_empty=True)
        source_shards = cache_shards(entry["cache"], allow_empty=True)
        if len(shards) != len(source_shards):
            raise ValueError(
                f"{target} holds {len(shards)} shards against {len(source_shards)} in {entry['cache']}; "
                "a slice did not finish, so the r4 cache is partial"
            )
        consolidate_shard_cache_ledgers(shard_cache_paths=shards, output_path=target, exemplar=CACHE_EXEMPLAR)
        entry["r4_shards"] = len(shards)
    payload = {
        "component": component,
        "caches": {
            name: (
                {"cache": entry["cache"], "missing": True}
                if entry.get("missing")
                else {
                    **{key: value for key, value in entry.items() if key not in ("cache", "scan", "delivered")},
                    "cache": entry["cache"],
                    "scan": dict(entry["scan"]),
                    "delivered": dict(entry["delivered"]),
                }
            )
            for name, entry in merged["caches"].items()
        },
    }
    write_report(payload, prefix_join(DECON_ROOT, f"final-{component}"))
    return payload


def check_cache(cache_dir: str) -> dict:
    """Read the first shard of one cache and report what the reader sees, to validate the pipeline."""
    shards = cache_shards(cache_dir)
    first = shards[0]
    samples = list(iter_documents(first))[:3]
    return {
        "cache": cache_dir,
        "shards": len(shards),
        "first_shard": first,
        "documents": shard_records(first),
        "token_lengths": [len(tokens) for _, tokens in samples],
        "sample": [text[:300] for text in (decoded_records(first).__next__()["text"],)],
        "ids": [record_id(first, index) for index, _ in samples],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("keys", "run", "finalize", "show", "check"))
    parser.add_argument("--components", default=",".join(COMPONENTS))
    parser.add_argument("--component", default="")
    parser.add_argument("--slice", default="0/1")
    parser.add_argument("--caches", default="", help="explicit cache directories instead of the component's")
    parser.add_argument("--max-workers", type=int, default=48)
    parser.add_argument("--no-drop", action="store_true", help="scan, score and mark without writing the r4 copy")
    args = parser.parse_args()
    configure_coreweave_s3()
    logging.basicConfig(level=logging.INFO)
    components = [name for name in args.components.split(",") if name]

    if args.mode == "keys":
        keys = build_component_keys(components, KEYS_ROOT, max_workers=args.max_workers)
        print(json.dumps({"keys": keys.keys_path, "counters": keys.counters}, indent=1))
        return

    if args.mode == "show":
        print(
            json.dumps(
                {
                    "items": ITEMS_DIR,
                    "models": list(decon_models().paths),
                    "version": MODELS_VERSION,
                    "cutoff": CUTOFF,
                    "window": WINDOW,
                    "decon_root": DECON_ROOT,
                },
                indent=1,
            )
        )
        return

    if args.mode == "finalize":
        for component in components:
            print(json.dumps(finalize_component(component), indent=1))
        return

    if args.mode == "check":
        caches = [path.strip() for path in args.caches.split(",") if path.strip()]
        print(json.dumps([check_cache(path) for path in caches], indent=1))
        return

    index, count = (int(value) for value in args.slice.split("/"))
    if not args.component:
        raise SystemExit("run needs --component")
    caches = [path.strip() for path in args.caches.split(",") if path.strip()] if args.caches else None
    print(
        json.dumps(
            run_component(
                args.component,
                slice_index=index,
                slice_count=count,
                max_workers=args.max_workers,
                drop=not args.no_drop,
                caches=caches,
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
