#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish the per-task mode pool revision and rebuild the shard manifest for shards not yet started.

The mode map (``mode_audit/task_modes.parquet``, from ``experiments/seed_rollouts/mode_map.py``) holds one
mode per pool task. This job applies it:

1. writes ``seed_tasks.filtered.mode.parquet``: the v3 pool rows plus ``MODE``, ``MODE_BASIS`` and (for the
   mixed source) ``BENCHMARK``, and the blueprint's ``ENVIRONMENT`` for ready rows that carried none;
2. leaves every shard of a source whose tasks all keep their mode untouched, byte for byte;
3. for a source whose mode changes, keeps every shard that already has objects untouched and rebuilds the
   remaining (task, teacher) pairs grouped by mode and harness, so a chat shard holds only chat tasks;
4. drops the pairs whose mode is agentic but whose environment is still to be built, recording them as
   held with their reason.

Coverage is exact: rebuilt pairs plus held pairs equal the pairs the old manifest carried.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("mode_apply")

PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
AGENTIC_ROOT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic"
POOL = f"{PREFIX}/seed_tasks.filtered.v3.parquet"
MAP = f"{PREFIX}/mode_audit/task_modes.parquet"
SHARDS = f"{PREFIX}/shards.parquet"
OUT_POOL = f"{PREFIX}/seed_tasks.filtered.mode.parquet"
OUT_SHARDS = f"{PREFIX}/mode_audit/shards.mode.parquet"
REPORT = f"{PREFIX}/mode_audit/apply_report.json"

SHARD_TARGET = 2000
PROGRAM_SEED = "20261222"
SHARD_ID_PATTERN = re.compile(
    r"(p\d+-[A-Za-z0-9_.\-]+__(?:[A-Za-z0-9_.\-]+)__[a-z]+__[A-Za-z0-9_.\-]+__\d{3})"
)


def stable_digest(*parts: str) -> str:
    return hashlib.sha256(":".join((PROGRAM_SEED, *parts)).encode("utf-8")).hexdigest()


class HashingWriter:
    """A write-only stream that hashes what passes through it."""

    def __init__(self, handle: Any) -> None:
        self._handle = handle
        self.sha256 = hashlib.sha256()
        self.bytes = 0

    def write(self, data: bytes) -> int:
        self.sha256.update(data)
        self.bytes += len(data)
        return self._handle.write(data)

    def flush(self) -> None:
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> HashingWriter:
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()


def read_map(fs: Any, path: str) -> dict[str, dict[str, Any]]:
    with fs.open(path, "rb") as stream:
        rows = pq.read_table(stream).to_pylist()
    log.info("mode map: %d rows", len(rows))
    return {row["POOL_TASK_KEY"]: row for row in rows}


def write_pool(fs: Any, source: str, target: str, modes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Copy the pool with the mode columns added and the ready blueprints' environment filled in."""
    added_environments = 0
    rows = 0
    bases: collections.Counter[str] = collections.Counter()
    with fs.open(source, "rb") as reader:
        parquet = pq.ParquetFile(reader)
        schema = parquet.schema_arrow
        extended = pa.schema(
            [
                *schema,
                pa.field("MODE", pa.string()),
                pa.field("MODE_BASIS", pa.string()),
                pa.field("BENCHMARK", pa.string()),
            ]
        )
        environment_index = extended.get_field_index("ENVIRONMENT")
        staged = tempfile.NamedTemporaryFile(suffix=".parquet", delete=False)
        staged.close()
        try:
            sink = pq.ParquetWriter(staged.name, extended, compression="zstd")
            for batch in parquet.iter_batches(batch_size=16384):
                rows += batch.num_rows
                keys = batch.column(schema.get_field_index("POOL_TASK_KEY")).to_pylist()
                environments = batch.column(schema.get_field_index("ENVIRONMENT")).to_pylist()
                mode_values: list[str] = []
                basis_values: list[str] = []
                benchmark_values: list[str | None] = []
                environment_values: list[str] = []
                for key, environment in zip(keys, environments, strict=True):
                    entry = modes[key]
                    mode_values.append(entry["MODE"])
                    basis_values.append(entry["MODE_BASIS"])
                    benchmark_values.append(entry["BENCHMARK"])
                    bases[entry["MODE_BASIS"]] += 1
                    if entry["ENVIRONMENT_DOC"] and not (environment or "").strip():
                        environment_values.append(entry["ENVIRONMENT_DOC"])
                        added_environments += 1
                    else:
                        environment_values.append(environment)
                arrays = [
                    pa.array(environment_values, pa.string()) if index == environment_index else batch.column(index)
                    for index in range(len(schema))
                ]
                arrays.extend(
                    [
                        pa.array(mode_values, pa.string()),
                        pa.array(basis_values, pa.string()),
                        pa.array(benchmark_values, pa.string()),
                    ]
                )
                sink.write_batch(pa.RecordBatch.from_arrays(arrays, schema=extended))
            sink.close()
            writer = HashingWriter(fs.open(target, "wb"))
            with open(staged.name, "rb") as source, writer:
                shutil.copyfileobj(source, writer, 1 << 20)
        finally:
            Path(staged.name).unlink(missing_ok=True)
    return {
        "path": target,
        "rows": rows,
        "sha256": writer.sha256.hexdigest(),
        "bytes": writer.bytes,
        "added_environments": added_environments,
        "bases": dict(sorted(bases.items())),
    }


def started_shards(fs: Any) -> dict[str, set[str]]:
    """Shard ids that already have objects, per fleet, so their rows are never rewritten."""
    roots = {"nonagentic": f"{PREFIX}/nonagentic", "agentic": AGENTIC_ROOT}
    started: dict[str, set[str]] = {}
    for fleet, prefix in roots.items():
        ids: set[str] = set()
        total = 0
        for path, _ in fs.find(prefix, detail=True).items():
            total += 1
            if total > 3000000:
                raise RuntimeError(f"refusing to walk more than 3000000 objects under {prefix}")
            match = SHARD_ID_PATTERN.search(path)
            if match:
                ids.add(match.group(1))
        started[fleet] = ids
        log.info("%s: %d objects, %d shards with objects", fleet, total, len(ids))
    return started


def chunk(task_keys: list[str]) -> list[list[str]]:
    sizes = [SHARD_TARGET] * (len(task_keys) // SHARD_TARGET)
    remainder = len(task_keys) % SHARD_TARGET
    if remainder:
        sizes.append(remainder)
    if len(sizes) > 1 and sizes[-1] < SHARD_TARGET // 4:
        short = sizes.pop()
        sizes[-1] += short
    out: list[list[str]] = []
    offset = 0
    for size in sizes:
        out.append(task_keys[offset : offset + size])
        offset += size
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", default=POOL)
    parser.add_argument("--map", default=MAP)
    parser.add_argument("--shards", default=SHARDS)
    parser.add_argument("--out-pool", default=OUT_POOL)
    parser.add_argument("--out-shards", default=OUT_SHARDS)
    parser.add_argument("--report", default=REPORT)
    args = parser.parse_args()

    fs, _ = filesystem_for(PREFIX)
    modes = read_map(fs, args.map)
    pool_summary = write_pool(fs, args.pool, args.out_pool, modes)
    log.info("pool revision %s", {key: pool_summary[key] for key in ("path", "sha256", "rows", "added_environments")})

    with fs.open(args.shards, "rb") as stream:
        parquet = pq.ParquetFile(stream)
        schema = parquet.schema_arrow
        rows = parquet.read().to_pylist()
    log.info("manifest rows: %d", len(rows))

    started = started_shards(fs)
    started_any = started["nonagentic"] | started["agentic"]
    old_ids = {row["shard_id"] for row in rows}
    started_known = {shard_id for shard_id in started_any if shard_id in old_ids}
    log.info("started manifest shards: %d (%d unknown ids ignored)", len(started_known), len(started_any - old_ids))

    by_source: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        by_source[row["source_slug"]].append(row)

    kept_rows: list[dict[str, Any]] = []
    new_rows: list[dict[str, Any]] = []
    held: list[dict[str, Any]] = []
    dropped_shards: list[dict[str, Any]] = []
    repeats: dict[str, int] = {}
    source_report: dict[str, Any] = {}

    for slug, source_rows in sorted(by_source.items()):
        source = source_rows[0]["source"]
        old_mode = "agentic" if source_rows[0]["agentic"] else "chat"
        task_keys = [key for row in source_rows for key in row["task_keys"]]
        pair_counts = collections.Counter((key, row["teacher"]) for row in source_rows for key in row["task_keys"])
        pairs = {pair: source_rows[0]["pass"] for pair in pair_counts}
        for row in source_rows:
            for key in row["task_keys"]:
                pairs[(key, row["teacher"])] = row["pass"]
        repeats[slug] = sum(pair_counts.values()) - len(pairs)
        mode_counts = collections.Counter(modes[key]["MODE"] for key in task_keys)
        held_keys = {key for key in task_keys if modes[key]["HELD"]}
        unchanged = set(mode_counts) == {old_mode} and not held_keys

        kept = [row for row in source_rows if row["shard_id"] in started_known]
        if unchanged:
            kept_rows.extend(source_rows)
            source_report[source] = {
                "slug": slug,
                "rows": len(task_keys),
                "old_mode": old_mode,
                "new_modes": dict(mode_counts),
                "held_rows": 0,
                "started_shards": sum(1 for row in source_rows if row["shard_id"] in started_known),
                "rebuilt_shards": 0,
                "changed": False,
            }
            continue

        kept_rows.extend(kept)
        covered = {(key, row["teacher"]) for row in kept for key in row["task_keys"]}
        remaining = {pair: pass_number for pair, pass_number in pairs.items() if pair not in covered}
        grouped: dict[tuple[str, int, str], list[str]] = collections.defaultdict(list)
        for (key, teacher), pass_number in sorted(remaining.items()):
            entry = modes[key]
            if entry["HELD"]:
                held.append(
                    {
                        "pool_task_key": key,
                        "source": source,
                        "source_slug": slug,
                        "benchmark": entry["BENCHMARK"],
                        "teacher": teacher,
                        "pass": pass_number,
                        "basis": entry["MODE_BASIS"],
                        "reason": entry["NOTE"],
                        "hosted_runner": entry["HOSTED_RUNNER"],
                    }
                )
                continue
            if entry["MODE"] == "chat":
                harness = "chat"
            else:
                harness = "pi" if int(stable_digest("harness", key, teacher)[:8], 16) % 2 == 0 else "opencode"
            grouped[(teacher, pass_number, harness)].append(key)

        template = source_rows[0]
        teacher_fields = {}
        for row in source_rows:
            teacher_fields.setdefault(
                row["teacher"],
                {
                    field: row[field]
                    for field in (
                        "teacher",
                        "teacher_display",
                        "teacher_slug",
                        "teacher_repo",
                        "teacher_revision",
                        "teacher_license",
                        "teacher_config",
                        "teacher_config_revision",
                        "teacher_max_context",
                        "region",
                    )
                },
            )

        rebuilt: list[dict[str, Any]] = []
        for (teacher, pass_number, harness), keys in sorted(grouped.items()):
            agentic = harness != "chat"
            keys.sort(key=lambda key: stable_digest("shard", slug, teacher, str(pass_number), key))
            base = f"p{pass_number}-{slug}__{teacher}__{harness}__shard__"
            used = [int(shard_id.rsplit("__", 1)[1]) for shard_id in old_ids if shard_id.startswith(base)]
            first_index = max(used) + 1 if used else 0
            for offset, keys_chunk in enumerate(chunk(keys)):
                index = first_index + offset
                has_blueprint = any(modes[key]["ENVIRONMENT_DOC"] for key in keys_chunk)
                new_rows.append(
                    {
                        **{field: template[field] for field in schema.names},
                        **teacher_fields[teacher],
                        "shard_id": f"{base}{index:03d}",
                        "pass": pass_number,
                        "queue_position": 0,
                        "source": source,
                        "source_slug": slug,
                        "agentic": agentic,
                        "harness": harness,
                        "runner": "shard",
                        "env_format": "json_dockerfile" if has_blueprint else ("none" if not agentic else template["env_format"]),
                        "execution_region": teacher_fields[teacher]["region"],
                        "pool": pool_summary["path"],
                        "pool_revision": pool_summary["sha256"],
                        "n_tasks": len(keys_chunk),
                        "task_ids": [],
                        "task_keys": keys_chunk,
                        "task_keys_sha256": hashlib.sha256("\n".join(keys_chunk).encode("utf-8")).hexdigest(),
                    }
                )
                rebuilt.append(new_rows[-1])

        new_ids = {row["shard_id"] for row in rebuilt}
        for row in source_rows:
            if row["shard_id"] in started_known or row["shard_id"] in new_ids:
                continue
            dropped_shards.append(
                {
                    "shard_id": row["shard_id"],
                    "source": source,
                    "agentic": row["agentic"],
                    "harness": row["harness"],
                    "n_tasks": row["n_tasks"],
                }
            )

        rebuilt_pairs = sum(row["n_tasks"] for row in rebuilt)
        held_pairs = sum(1 for item in held if item["source"] == source)
        kept_pairs = sum(row["n_tasks"] for row in kept)
        if kept_pairs + rebuilt_pairs + held_pairs != sum(pair_counts.values()):
            log.error(
                "%s: kept %d + rebuilt %d + held %d != pairs %d (tasks %d, remaining %d)",
                slug,
                kept_pairs,
                rebuilt_pairs,
                held_pairs,
                sum(pair_counts.values()),
                len(task_keys),
                len(remaining),
            )
        source_report[source] = {
            "slug": slug,
            "rows": len(task_keys),
            "old_mode": old_mode,
            "new_modes": dict(sorted(mode_counts.items())),
            "held_rows": len(held_keys),
            "started_shards": len(kept),
            "rebuilt_shards": len(rebuilt),
            "dropped_unstarted_shards": sum(1 for item in dropped_shards if item["source"] == source),
            "changed": True,
        }

    task_ids = read_task_ids(fs)
    for row in new_rows:
        row["task_ids"] = [task_ids[key] for key in row["task_keys"]]

    all_rows = [*kept_rows, *new_rows]
    all_rows.sort(
        key=lambda row: (
            row["pass"],
            0 if row["shard_id"] in started_known else 1,
            row["queue_position"] if row["shard_id"] in started_known else stable_digest("queue", row["shard_id"]),
        )
    )
    for position, row in enumerate(all_rows, start=1):
        row["queue_position"] = position

    verify(all_rows, held, modes)
    table = pa.Table.from_pylist(all_rows, schema=schema)
    with fs.open(args.out_shards, "wb") as stream:
        pq.write_table(table, stream)
    log.info("wrote %s with %d shards", args.out_shards, table.num_rows)

    repeated = sum(repeats.values())
    if repeated:
        log.warning("the original manifest repeats %d (task, teacher) pairs: %s", repeated, dict(sorted(repeats.items(), key=lambda item: -item[1])[:10]))
    original_pairs = sum(row["n_tasks"] for row in rows)
    new_pairs = sum(row["n_tasks"] for row in all_rows)
    if new_pairs + len(held) != original_pairs:
        raise ValueError(f"coverage mismatch: {new_pairs} manifest pairs + {len(held)} held != {original_pairs} original")
    report = {
        "pool": pool_summary,
        "shards_manifest": args.out_shards,
        "original": {"shards": len(rows), "pairs": original_pairs},
        "new": {"shards": len(all_rows), "pairs": new_pairs, "agentic_pairs": sum(row["n_tasks"] for row in all_rows if row["agentic"]), "chat_pairs": sum(row["n_tasks"] for row in all_rows if not row["agentic"])},
        "held": {
            "pairs": len(held),
            "tasks": len({item["pool_task_key"] for item in held}),
            "sources": dict(sorted(collections.Counter(item["source"] for item in held).items())),
            "benchmarks": dict(sorted(collections.Counter(item["benchmark"] for item in held if item["benchmark"]).items())),
        },
        "dropped_unstarted_shards": {
            "count": len(dropped_shards),
            "by_source": dict(sorted(collections.Counter(item["source"] for item in dropped_shards).items())),
        },
        "started_shards": sorted(started_known),
        "started_by_source_and_mode": {
            f"{slug}::{('agentic' if agentic else 'chat')}": count
            for (slug, agentic), count in sorted(
                collections.Counter((row["source_slug"], row["agentic"]) for row in kept_rows).items()
            )
        },
        "sources": source_report,
        "held_sample": held[:20],
    }
    with fs.open(args.report, "wb") as stream:
        stream.write(json.dumps(report, indent=1, sort_keys=True, default=str).encode("utf-8"))
    log.info("coverage: %d manifest pairs + %d held = %d", new_pairs, len(held), original_pairs)
    log.info("wrote %s", args.report)


def read_task_ids(fs: Any) -> dict[str, str]:
    """Pool task keys to the pool's own TASK_ID, for the rebuilt rows' provenance column."""
    task_ids: dict[str, str] = {}
    with fs.open(POOL, "rb") as stream:
        parquet = pq.ParquetFile(stream)
        for batch in parquet.iter_batches(batch_size=65536, columns=["POOL_TASK_KEY", "TASK_ID"]):
            task_ids.update(zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True))
    return task_ids


def verify(
    all_rows: list[dict[str, Any]], held: list[dict[str, Any]], modes: dict[str, dict[str, Any]]
) -> None:
    ids = [row["shard_id"] for row in all_rows]
    duplicates = [shard_id for shard_id, count in collections.Counter(ids).items() if count > 1]
    if duplicates:
        raise ValueError(f"duplicate shard ids: {duplicates[:5]}")
    held_keys = {item["pool_task_key"] for item in held}
    for row in all_rows:
        if row["n_tasks"] != len(row["task_keys"]):
            raise ValueError(f"{row['shard_id']} task count mismatch")
        if row["agentic"] and row["harness"] not in {"pi", "opencode"}:
            raise ValueError(f"{row['shard_id']} is agentic with harness {row['harness']}")
        if not row["agentic"] and row["harness"] != "chat":
            raise ValueError(f"{row['shard_id']} is chat with harness {row['harness']}")
        if row["pool"] != OUT_POOL:
            continue
        expected = "agentic" if row["agentic"] else "chat"
        for key in row["task_keys"]:
            if key in held_keys:
                raise ValueError(f"{row['shard_id']} carries a held task")
            if modes[key]["MODE"] != expected:
                raise ValueError(f"{row['shard_id']} mixes modes")


if __name__ == "__main__":
    main()
