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
import json
import logging
import os
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pyarrow as pa
from fray.types import ResourceConfig
from levanter.store.cache import CacheLedger, TreeCache, write_levanter_cache
from marin.datakit.decon import (
    ITEMS_SUBDIR,
    WINDOW,
    DeconKeys,
    DeconScan,
    ScoreWorkers,
    _index,
    build_keys,
    mark_source,
    score_pairs,
)
from marin.datakit.decon_keys import MAX_DOC_CHARS, Candidate, long_record_pairs, record_pairs
from marin.datakit.decon_tables import read_table, write_table
from marin.execution.artifact import ARTIFACT_LOAD_CONTEXT_KEY
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from transformers import AutoTokenizer, PreTrainedTokenizer
from zephyr import counters
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset
from zephyr.runners import InlineRunner

from experiments.datakit.decontam.config import (
    CPU_SCORE_WORKERS,
    CUTOFF,
    FLAGGED_SAMPLE_SIZE,
    GPU_SCORE_WORKERS,
    MODELS_VERSION,
    decon_models,
)
from experiments.lce_mix_natural.inventory import consolidate_finished_shards
from experiments.lce_mix_natural.mix import (
    BAND_NAMES,
    ITEMS_DIR,
    MULTILINGUAL_SOURCES,
    component_caches,
    multilingual_cache_dir,
    r4_cache_dir,
)
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

DECON_ROOT = "s3://marin-us-east-02a/marin/lcemix/decon/2026.12.23-r4"
# The key table is counted over a bounded sample of each reference shard, so its counter files are
# keyed to that sample and live apart from any earlier full-shard attempt.
KEYS_ROOT = f"{DECON_ROOT}/keys-bounded"
RECOVERED_KEYS_ROOT = f"{KEYS_ROOT}/recovered-locators"
REFERENCE_TOKENS = 200_000
CACHE_EXEMPLAR = {"input_ids": np.empty(0, dtype=np.int32)}
# Resources of one cache shard's task: it holds a decode window of about one million tokens.
SHARD_WORKER = ResourceConfig(cpu=2, ram="16g", disk="24g")
MARK_WORKER = ResourceConfig(cpu=2, ram="16g", disk="8g")
# The LCE cuts contain relatively few large pair files. Smaller score tasks spread them over
# the available CPUs and checkpoint each completed file before a worker can be preempted.
LCE_SCORE_WORKERS = replace(CPU_SCORE_WORKERS, pairs_per_worker=500, files_per_task=1)
LCE_GPU_SCORE_WORKERS = replace(GPU_SCORE_WORKERS, max_workers=4, pairs_per_worker=50_000, files_per_task=4)
# Tokens decoded per read window; a long document is decoded whole within its window's list.
DECODE_WINDOW_TOKENS = 1_000_000
# Tokens scanned per preemption-safe decode-batch task (~20-45s on 2 CPUs).
SCAN_BATCH_TOKENS = 4_000_000
KEYS_PER_CACHE = 1
COMPONENTS = ("A", "B1", "B2", "C", "D")


def cache_key(cache_dir: str) -> str:
    """A stable directory name for one cache's decontamination artifacts."""
    relative = cache_dir.split("://", 1)[-1].split("/marin/", 1)[-1]
    return relative.rstrip("/").replace("/", "_").replace("@", "_")


def cache_shards(cache_dir: str, *, allow_empty: bool = False) -> list[str]:
    """The shard directories of a finished flat cache, in ledger order."""
    ledger = CacheLedger.load(cache_dir)
    if not ledger.is_finished:
        raise ValueError(f"unfinished cache: {cache_dir}")
    shards = [prefix_join(cache_dir, name) for name in ledger.finished_shards if ledger.shard_rows[name]]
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


def shard_decode_batches(shard: str, *, max_tokens: int = SCAN_BATCH_TOKENS) -> list[tuple[int, int]]:
    """Partition one shard's documents into contiguous ``(start_row, stop_row)`` batches of up to *max_tokens*."""
    field, cache = _input_ids_field(shard)
    rows = int(field.num_rows)
    if rows <= 0:
        return []
    offsets = np.asarray(asyncio.run(cache.flat_field_document_offsets("input_ids", 0, rows)), dtype=np.int64)
    batches: list[tuple[int, int]] = []
    start = 0
    while start < rows:
        base = int(offsets[start])
        stop = int(np.searchsorted(offsets, base + max_tokens, side="right")) - 1
        stop = min(max(stop, start + 1), rows)
        batches.append((start, stop))
        start = stop
    return batches


def iter_document_range(shard: str, start_row: int, stop_row: int) -> Iterator[tuple[int, np.ndarray]]:
    """Documents ``[start_row, stop_row)`` of one shard as ``(row index, token ids)``, windowed by token count."""
    if start_row >= stop_row:
        return
    field, cache = _input_ids_field(shard)
    offsets = np.asarray(
        asyncio.run(cache.flat_field_document_offsets("input_ids", start_row, stop_row)), dtype=np.int64
    )
    rel_start = 0
    count = stop_row - start_row
    while rel_start < count:
        base = int(offsets[rel_start])
        rel_stop = int(np.searchsorted(offsets, base + DECODE_WINDOW_TOKENS, side="right")) - 1
        rel_stop = min(max(rel_stop, rel_start + 1), count)
        low, high = int(offsets[rel_start]), int(offsets[rel_stop])
        data = np.asarray(field.data[low:high].read().result())
        for rel in range(rel_start, rel_stop):
            yield start_row + rel, data[int(offsets[rel]) - low : int(offsets[rel + 1]) - low]
        rel_start = rel_stop


def iter_documents(shard: str) -> Iterator[tuple[int, np.ndarray]]:
    """Each document of one shard as ``(row index, token ids)``, reading about a million tokens at a time."""
    field, _cache = _input_ids_field(shard)
    rows = int(field.num_rows)
    if rows <= 0:
        return
    yield from iter_document_range(shard, 0, rows)


_DECODER: PreTrainedTokenizer | None = None


def decoder() -> PreTrainedTokenizer:
    """The Marin tokenizer, loaded once per worker process."""
    global _DECODER
    if _DECODER is None:
        _DECODER = AutoTokenizer.from_pretrained(marin_tokenizer)
    return _DECODER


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
    recovered = keys_path(RECOVERED_KEYS_ROOT)
    if output == KEYS_ROOT and StoragePath(recovered).exists():
        output = RECOVERED_KEYS_ROOT
    return DeconKeys.model_validate_json(
        StoragePath(keys_path(output)).read_text(), context={ARTIFACT_LOAD_CONTEXT_KEY: True}
    )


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


def contaminated_rows(marks_dir: str, shards: Sequence[str]) -> dict[str, list[str]]:
    """Each shard's contaminated record ids, read from the mark stage's attribute files."""
    found: dict[str, list[str]] = {}
    for shard in shards:
        name = os.path.basename(os.path.normpath(shard))
        path = prefix_join(marks_dir, name)
        table = read_table(path, ["id", "contaminated", "matched_items", "max_score"])
        rows = table.to_pylist()
        hits = [row["id"] for row in rows if row["contaminated"]]
        if hits:
            found[name] = hits
    return found


def _target_of(r4_dir: str, shard: str) -> str:
    return prefix_join(r4_dir, os.path.basename(os.path.normpath(shard)))


def _deliver_shard(task: tuple[str, str, list[str]]) -> dict:
    """Copy one clean shard, or rewrite one shard without its contaminated documents."""
    shard, target, contaminated = task
    done = StoragePath(prefix_join(target, "decon-done.json"))
    if done.exists():
        return json.loads(done.read_text())
    dropped = set(contaminated)
    if not dropped:
        fs, source_path = url_to_fs(shard)
        _, target_path = url_to_fs(target)
        files = sorted(fs.find(source_path))
        destinations = [f"{target_path}/{path.removeprefix(source_path.rstrip('/') + '/')}" for path in files]
        if StoragePath(target).scheme != "s3":
            for directory in {os.path.dirname(path) for path in destinations}:
                fs.makedirs(directory, exist_ok=True)
        fs.copy(files, destinations)
        result = {"target": target, "copied": True, "dropped": 0, "written": shard_records(shard)}
    else:
        kept = ({"input_ids": tokens} for row, tokens in iter_documents(shard) if record_id(shard, row) not in dropped)
        written = write_levanter_cache(kept, target, metadata={}, batch_size=16)
        if written["count"] != shard_records(shard) - len(dropped):
            raise ValueError(f"inconsistent drop count for {shard}")
        result = {"target": target, "copied": False, "dropped": len(dropped), "written": written["count"]}
    done.parent.mkdirs()
    done.write_text(json.dumps(result))
    return result


def deliver_cache(
    cache_dir: str,
    shards: Sequence[str],
    hits: dict[str, list[str]],
    *,
    max_workers: int,
    context: ZephyrContext | None = None,
) -> dict[str, int]:
    """Write every shard of *shards* at the cache's r4 path, dropping the marked documents."""
    target_dir = r4_cache_dir(cache_dir)
    tasks = [
        (shard, _target_of(target_dir, shard), hits.get(os.path.basename(os.path.normpath(shard)), []))
        for shard in shards
    ]
    context = context or ZephyrContext(
        name=f"decon-drop-{cache_key(cache_dir)}", resources=SHARD_WORKER, max_workers=max_workers
    )
    outcome = context.execute(Dataset.from_list(tasks).map(_deliver_shard), map_task_resources=SHARD_WORKER)
    written = [row for row in outcome.results]
    return {
        "shards": len(written),
        "rewritten": sum(1 for row in written if not row.get("copied") and not row.get("skipped")),
        "copied": sum(1 for row in written if row.get("copied")),
        "skipped": sum(1 for row in written if row.get("skipped")),
        "dropped": sum(int(row.get("dropped", 0)) for row in written),
    }


def _batch_tag(batch_idx: int, num_batches: int) -> str:
    return f"batch-{batch_idx:05d}-of-{num_batches:05d}"


def _scan_batch_task(
    task: tuple[str, str, int, int, int, int, str, int, str, str, str],
) -> dict:
    """Scan one decode-batch ``[start_row, stop_row)`` of one shard, writing batch-level done markers."""
    (
        shard,
        name,
        batch_idx,
        num_batches,
        start_row,
        stop_row,
        locators_path,
        width,
        batch_pairs_dir,
        batch_stats_dir,
        stats_dir,
    ) = task
    shard_done = StoragePath(prefix_join(stats_dir, f"{name}.json"))
    if shard_done.exists():
        return {"file": name, "batch": batch_idx, "skipped": True}
    tag = _batch_tag(batch_idx, num_batches)
    batch_done = StoragePath(prefix_join(prefix_join(batch_stats_dir, name), f"{tag}.json"))
    if batch_done.exists():
        return json.loads(batch_done.read_text())
    table, locators = _index(locators_path)
    tok = decoder()
    stats = {
        "file": name,
        "batch": batch_idx,
        "records": 0,
        "chars": 0,
        "candidate_records": 0,
        "pairs": 0,
        "long_records": 0,
    }
    found: list[Candidate] = []
    for row, tokens in iter_document_range(shard, start_row, stop_row):
        text = tok.decode(tokens.tolist(), skip_special_tokens=True)
        rec_id = record_id(shard, row)
        stats["records"] += 1
        stats["chars"] += len(text)
        if len(text) > MAX_DOC_CHARS:
            stats["long_records"] += 1
            pairs = long_record_pairs(rec_id, text, table, locators, width)
        else:
            pairs = record_pairs(rec_id, text, table, locators, width)
        stats["candidate_records"] += bool(pairs)
        found += pairs
    stats["pairs"] = len(found)
    if found:
        pair_out = prefix_join(prefix_join(batch_pairs_dir, name), f"{tag}.parquet")
        StoragePath(pair_out).parent.mkdirs()
        write_table(pa.Table.from_pylist([asdict(pair) for pair in found]), pair_out)
    counters.pipeline.update_counter("decon/candidate_records", stats["candidate_records"])
    counters.pipeline.update_counter("decon/pairs", stats["pairs"])
    batch_done.parent.mkdirs()
    batch_done.write_text(json.dumps(stats))
    return stats


def _merge_shard_batches(
    name: str,
    num_batches: int,
    *,
    pairs_dir: str,
    stats_dir: str,
    batch_pairs_dir: str,
    batch_stats_dir: str,
) -> dict:
    """Combine one shard's decode-batch outputs into canonical ``pairs/<name>`` and ``stats/<name>.json``."""
    shard_done = StoragePath(prefix_join(stats_dir, f"{name}.json"))
    if shard_done.exists():
        return json.loads(shard_done.read_text())
    merged_stats = {"file": name, "records": 0, "chars": 0, "candidate_records": 0, "pairs": 0, "long_records": 0}
    pair_tables: list[pa.Table] = []
    for batch_idx in range(num_batches):
        tag = _batch_tag(batch_idx, num_batches)
        batch_done = StoragePath(prefix_join(prefix_join(batch_stats_dir, name), f"{tag}.json"))
        if not batch_done.exists():
            raise RuntimeError(f"missing scan batch marker {batch_done}")
        part = json.loads(batch_done.read_text())
        for key in ("records", "chars", "candidate_records", "pairs", "long_records"):
            merged_stats[key] += int(part[key])
        if part["pairs"]:
            pair_path = prefix_join(prefix_join(batch_pairs_dir, name), f"{tag}.parquet")
            pair_tables.append(read_table(pair_path))
    if pair_tables:
        write_table(pa.concat_tables(pair_tables), prefix_join(pairs_dir, name))
    shard_done.parent.mkdirs()
    shard_done.write_text(json.dumps(merged_stats))
    return merged_stats


def scan_cache_shards(
    shards: Sequence[str],
    keys: DeconKeys,
    output_path: str,
    *,
    max_workers: int,
    max_batch_tokens: int = SCAN_BATCH_TOKENS,
    zephyr_context: ZephyrContext | None = None,
) -> DeconScan:
    """Scan *shards* in preemption-safe decode-batch tasks, writing canonical ``stats/<name>.json`` done markers."""
    pairs_dir = prefix_join(output_path, "pairs")
    stats_dir = prefix_join(output_path, "stats")
    batch_pairs_dir = prefix_join(output_path, "pairs_batches")
    batch_stats_dir = prefix_join(output_path, "stats_batches")

    all_stats: dict[str, dict] = {}
    pending: list[tuple[str, str]] = []
    for shard in shards:
        name = os.path.basename(os.path.normpath(shard))
        done = StoragePath(prefix_join(stats_dir, f"{name}.json"))
        if done.exists():
            all_stats[name] = json.loads(done.read_text())
        else:
            pending.append((shard, name))

    if pending:
        with ThreadPoolExecutor(max_workers=min(16, len(pending))) as pool:
            planned = list(pool.map(lambda item: shard_decode_batches(item[0], max_tokens=max_batch_tokens), pending))
        batch_tasks: list[tuple[str, str, int, int, int, int, str, int, str, str, str]] = []
        shard_counts: list[tuple[str, int]] = []
        for (shard, name), batches in zip(pending, planned, strict=True):
            if not batches:
                empty = {"file": name, "records": 0, "chars": 0, "candidate_records": 0, "pairs": 0, "long_records": 0}
                done = StoragePath(prefix_join(stats_dir, f"{name}.json"))
                done.parent.mkdirs()
                done.write_text(json.dumps(empty))
                all_stats[name] = empty
                continue
            shard_counts.append((name, len(batches)))
            for batch_idx, (start_row, stop_row) in enumerate(batches):
                batch_tasks.append(
                    (
                        shard,
                        name,
                        batch_idx,
                        len(batches),
                        start_row,
                        stop_row,
                        keys.locators_path,
                        keys.width,
                        batch_pairs_dir,
                        batch_stats_dir,
                        stats_dir,
                    )
                )
        if batch_tasks:
            logger.info("scanning %d decode batches across %d pending shards", len(batch_tasks), len(shard_counts))
            context = zephyr_context or ZephyrContext(
                name="decon-scan",
                resources=SHARD_WORKER,
                max_workers=min(max_workers, len(batch_tasks)),
                stage_runner_factory=InlineRunner,
            )
            context.execute(Dataset.from_list(batch_tasks).map(_scan_batch_task), map_task_resources=SHARD_WORKER)
            with ThreadPoolExecutor(max_workers=min(16, len(shard_counts))) as pool:
                merged = list(
                    pool.map(
                        lambda item: _merge_shard_batches(
                            item[0],
                            item[1],
                            pairs_dir=pairs_dir,
                            stats_dir=stats_dir,
                            batch_pairs_dir=batch_pairs_dir,
                            batch_stats_dir=batch_stats_dir,
                        ),
                        shard_counts,
                    )
                )
            for row in merged:
                all_stats[row["file"]] = row

    return DeconScan(
        pairs_dir=pairs_dir,
        pair_files=sorted(name for name, st in all_stats.items() if st["pairs"]),
        counters={
            f"decon/{field}": sum(int(st[field]) for st in all_stats.values())
            for field in ("records", "candidate_records", "pairs", "long_records")
        },
    )


def finish_cache(
    cache_dir: str,
    shards: Sequence[str],
    keys: DeconKeys,
    scan: DeconScan,
    *,
    max_workers: int,
    drop: bool,
    score_workers: ScoreWorkers = LCE_SCORE_WORKERS,
    scan_context: ZephyrContext | None = None,
) -> dict:
    """Score, mark and (optionally) drop a previously scanned cache, returning its counts."""
    root = prefix_join(prefix_join(DECON_ROOT, "caches"), cache_key(cache_dir))
    scores = score_pairs(
        scan=scan,
        keys=keys,
        scorer=replace(decon_models(), cpu_threads=score_workers.resources.cpu),
        score_workers=score_workers,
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
            zephyr_context=scan_context,
        )
        hits = contaminated_rows(marks.main_output_dir, paired)
    delivered = deliver_cache(cache_dir, shards, hits, max_workers=max_workers, context=scan_context) if drop else {}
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
    score_workers: ScoreWorkers = LCE_SCORE_WORKERS,
    caches: Sequence[str] | None = None,
    report_name: str | None = None,
) -> dict:
    """One job's share of one component: its slice of every cache's shards."""
    keys = load_keys(KEYS_ROOT)
    report: dict[str, Any] = {"component": component, "slice": [slice_index, slice_count], "caches": {}}
    selected = list(caches) if caches else component_caches((component,))
    completed: dict[str, Future[dict]] = {}
    with (
        ZephyrContext(
            name=f"decon-{component}-{slice_index}",
            resources=SHARD_WORKER,
            max_workers=max_workers,
            stage_runner_factory=InlineRunner,
        ) as scan_context,
        ThreadPoolExecutor(max_workers=1) as finishing,
    ):
        for cache_dir in selected:
            if not StoragePath(cache_dir).exists():
                raise FileNotFoundError(f"missing source cache: {cache_dir}")
            found = cache_shards(cache_dir, allow_empty=True)
            if not found:
                if slice_index == 0:
                    logger.info("%s holds no documents; its r4 copy is an empty ledger", cache_dir)
                    report["caches"][cache_key(cache_dir)] = {"cache": cache_dir, "empty": True}
                continue
            mine = [shard for position, shard in enumerate(found) if position % slice_count == slice_index]
            if not mine:
                continue
            logger.info("%s: %d of %d shards", cache_dir, len(mine), len(found))
            name = cache_key(cache_dir)
            scan = scan_cache_shards(
                mine,
                keys,
                prefix_join(DECON_ROOT, f"caches/{name}/scan"),
                max_workers=max_workers,
                zephyr_context=scan_context,
            )
            # Keep the scan pool occupied while the previous cache's separate score workers run.
            completed[name] = finishing.submit(
                copy_context().run,
                finish_cache,
                cache_dir,
                mine,
                keys,
                scan,
                max_workers=max_workers,
                drop=drop,
                score_workers=score_workers,
                scan_context=scan_context,
            )
        for name, future in completed.items():
            report["caches"][name] = future.result()
    report_name = report_name or f"{component}-{slice_index}-of-{slice_count}"
    write_report(report, prefix_join(prefix_join(DECON_ROOT, "reports"), report_name))
    return report


def write_report(report: dict, directory: str) -> None:
    StoragePath(directory).mkdirs()
    StoragePath(prefix_join(directory, "report.json")).write_text(json.dumps(report, indent=1))


def _completed_delivery(target: str) -> dict:
    return json.loads(StoragePath(prefix_join(target, "decon-done.json")).read_text())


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
        source_shards = cache_shards(entry["cache"], allow_empty=True)
        if entry["shards"] != len(source_shards):
            raise ValueError(f"incomplete or duplicate scan reports for {entry['cache']}")
        targets = [_target_of(target, source) for source in source_shards]
        with ThreadPoolExecutor(max_workers=24) as pool:
            deliveries = list(pool.map(_completed_delivery, targets))
        if sum(row["dropped"] for row in deliveries) != entry["documents"]:
            raise ValueError(f"drop counts disagree with mark reports for {entry['cache']}")
        shards = [dest for dest, done in zip(targets, deliveries, strict=True) if done["written"]]
        ledger = consolidate_finished_shards(shards, target)
        if ledger.total_num_rows + entry["documents"] != entry["scan"]["decon/records"]:
            raise ValueError(f"scan and retained row counts disagree for {entry['cache']}")
        entry["r4_shards"] = len(shards)
    expected = {cache_key(path) for path in component_caches((component,))}
    missing = expected - set(merged["caches"])
    missing.update(name for name, entry in merged["caches"].items() if entry.get("missing"))
    if missing:
        raise ValueError(f"missing completed decontamination reports for {sorted(missing)}")
    payload = {
        "component": component,
        "totals": {
            "caches": len(merged["caches"]),
            "scanned_documents": sum(entry["scan"]["decon/records"] for entry in merged["caches"].values()),
            "contaminated_documents": sum(entry["documents"] for entry in merged["caches"].values()),
            "shards_with_hits": sum(entry["shards_with_hits"] for entry in merged["caches"].values()),
        },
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
    parser.add_argument("--exclude-multilingual", action="store_true")
    parser.add_argument("--language", default="", help="scan only the completed caches of this finepdfs language")
    parser.add_argument("--max-workers", type=int, default=48)
    parser.add_argument("--score-device", choices=("cpu", "cuda"), default="cpu")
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
            result = finalize_component(component)
            print(json.dumps({"component": component, **result["totals"]}, indent=1))
        return

    if args.mode == "check":
        caches = [path.strip() for path in args.caches.split(",") if path.strip()]
        print(json.dumps([check_cache(path) for path in caches], indent=1))
        return

    index, count = (int(value) for value in args.slice.split("/"))
    if not args.component:
        raise SystemExit("run needs --component")
    caches = [path.strip() for path in args.caches.split(",") if path.strip()] if args.caches else None
    ml_caches = {
        multilingual_cache_dir(language, band) for language in MULTILINGUAL_SOURCES for band in range(len(BAND_NAMES))
    }
    report_name = None
    if args.exclude_multilingual:
        caches = [path for path in component_caches((args.component,)) if path not in ml_caches]
    if args.language:
        caches = [multilingual_cache_dir(args.language, band) for band in range(len(BAND_NAMES))]
        report_name = f"A-ml-{args.language.rsplit('/', 1)[-1]}-{index}-of-{count}"
    print(
        json.dumps(
            run_component(
                args.component,
                slice_index=index,
                slice_count=count,
                max_workers=args.max_workers,
                drop=not args.no_drop,
                score_workers=LCE_GPU_SCORE_WORKERS if args.score_device == "cuda" else LCE_SCORE_WORKERS,
                caches=caches,
                report_name=report_name,
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
