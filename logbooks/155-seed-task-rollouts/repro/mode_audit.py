#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-task chat/agentic evidence for the v4 seed-task pool (marin-logbooks#155, mode audit).

The rollout program decides chat versus agentic once per source, from the pool manifest's
``agentic`` column. That is wrong for mixed sources: Ricardo Stage 3 carries SWE-Bench Pro,
Terminal-Bench, TB-Science, DeepSWE, PaperBench and SWE-bench Science rows and runs every one
of them as a single chat call.

This job measures what each source actually needs, per task, from the filtered pool: the
distinct value counts of every split-like metadata column (notably ``benchmark`` for Ricardo and
``split``/``subset`` elsewhere), the environment and harness each row declares, message and tool
shape for Ricardo's trajectory rows, and a few sample prompts per split.

Output is one small JSON at ``$PREFIX/mode_audit/evidence.json``.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --no-wait \
        --cpu 8 --memory 64GB --disk 20GB -- python logbooks/155-seed-task-rollouts/repro/mode_audit.py
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
from typing import Any

import pyarrow.parquet as pq

from rigging.filesystem.buckets import filesystem_for

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("mode_audit")

PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
POOL = f"{PREFIX}/seed_tasks.filtered.v3.parquet"
OUT = f"{PREFIX}/mode_audit/evidence.json"

RICARDO = "Ricardo Stage 3"

# Columns that carry a split identity. Everything here is cheap to read; the value counts are
# capped so a high-cardinality column is reported as an overflow instead of being exploded.
SPLIT_COLUMNS = (
    "benchmark",
    "BENCHMARK",
    "split",
    "SPLIT",
    "subset",
    "SUBSET",
    "category",
    "CATEGORY",
    "task_type",
    "TASK_TYPE",
    "domain_name",
    "DOMAIN_NAME",
    "question_type",
    "QUESTION_TYPE",
    "dataset",
    "DATASET",
    "topic",
    "TOPIC",
    "difficulty",
    "DIFFICULTY",
    "capability",
    "CAPABILITY",
    "family",
    "task_family",
    "subdomain",
    "benchmark_name",
    "lang",
    "language",
)
MAX_DISTINCT = 400
SAMPLES_PER_SPLIT = 3
TASK_HEAD = 700
ENV_HEAD = 400


def head(value: Any, limit: int) -> str:
    return ("" if value is None else str(value))[:limit]


def split_key(row: dict[str, Any]) -> str:
    """Name the split a row belongs to as ``column=value`` from the first non-empty candidate."""
    for name in SPLIT_COLUMNS:
        value = row.get(name)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return f"{name}={text}"
    return "none"


def value_counts_pass(parquet: pq.ParquetFile, columns: list[str], max_distinct: int) -> dict[str, Any]:
    counts: dict[str, dict[str, collections.Counter[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(collections.Counter)
    )
    overflow: dict[str, set[str]] = collections.defaultdict(set)
    rows: collections.Counter[str] = collections.Counter()
    for batch in parquet.iter_batches(batch_size=32768, columns=columns):
        for row in batch.to_pylist():
            source = row["SOURCE"]
            rows[source] += 1
            for name in columns:
                if name == "SOURCE":
                    continue
                value = row.get(name)
                if value is None:
                    continue
                text = str(value).strip()
                if not text:
                    continue
                if name in overflow[source]:
                    continue
                counter = counts[source][name]
                if text not in counter and len(counter) >= max_distinct:
                    overflow[source].add(name)
                    counts[source].pop(name, None)
                    continue
                counter[text] += 1
    return {"rows": rows, "counts": counts, "overflow": overflow}


def detail_pass(parquet: pq.ParquetFile, columns: list[str]) -> dict[str, Any]:
    env_stats: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    lengths: dict[str, list[int]] = collections.defaultdict(list)
    samples: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    env_samples: dict[str, dict[str, str]] = collections.defaultdict(dict)
    for batch in parquet.iter_batches(batch_size=8192, columns=columns):
        for row in batch.to_pylist():
            source = row["SOURCE"]
            environment = (row.get("ENVIRONMENT") or "").strip()
            files = (row.get("ENVIRONMENT_FILES") or "").strip()
            harness = (row.get("HARNESS") or "").strip()
            kind = "none"
            if environment:
                kind = "dockerfile_text" if environment.upper().startswith("FROM") else "json_env"
            if files:
                kind += "+files"
            env_stats[source][f"env_{kind}"] += 1
            env_stats[source][f"harness_{harness or 'empty'}"] += 1
            if len(lengths[source]) < 4000:
                lengths[source].append(len(row.get("TASK") or ""))
            key = split_key(row)
            bucket = samples[source][key]
            if len(bucket) < SAMPLES_PER_SPLIT:
                bucket.append(
                    {
                        "task_id": head(row.get("TASK_ID"), 200),
                        "harness": harness,
                        "env_kind": kind,
                        "task_head": head(row.get("TASK"), TASK_HEAD),
                        "environment_head": head(environment, ENV_HEAD),
                    }
                )
            if environment and kind not in env_samples[source]:
                env_samples[source][kind] = head(environment, ENV_HEAD)
    return {"env_stats": env_stats, "lengths": lengths, "samples": samples, "env_samples": env_samples}


def ricardo_pass(parquet: pq.ParquetFile, names: list[str]) -> dict[str, Any]:
    stats: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    tool_rows: dict[str, int] = collections.Counter()
    message_lengths: dict[str, list[int]] = collections.defaultdict(list)
    task_ids: dict[str, list[str]] = collections.defaultdict(list)
    first_messages: dict[str, list[str]] = collections.defaultdict(list)
    roles: dict[str, list[str]] = collections.defaultdict(list)
    wanted = ["SOURCE", "benchmark", "task_id", "TASK_ID", "messages", "tools"]
    columns = [name for name in wanted if name in names]
    for batch in parquet.iter_batches(batch_size=512, columns=columns):
        for row in batch.to_pylist():
            if row["SOURCE"] != RICARDO:
                continue
            benchmark = row.get("benchmark") or "none"
            stats[benchmark]["rows"] += 1
            tools = row.get("tools")
            if tools:
                tool_rows[benchmark] += 1
                stats[benchmark][f"tools_len_p50_class_{len(str(tools)) // 2000}"] += 1
            messages = row.get("messages")
            if messages:
                message_lengths[benchmark].append(len(messages))
                if len(roles[benchmark]) < 2:
                    roles[benchmark].append(
                        ",".join(str((message or {}).get("role")) for message in messages[:12])
                    )
                if len(first_messages[benchmark]) < 2:
                    for message in messages:
                        if (message or {}).get("role") == "user":
                            first_messages[benchmark].append(head(message.get("content"), TASK_HEAD))
                            break
            if len(task_ids[benchmark]) < 5:
                task_ids[benchmark].append(head(row.get("TASK_ID"), 200))
    summary: dict[str, Any] = {}
    for benchmark, counter in sorted(stats.items()):
        lengths = sorted(message_lengths[benchmark])
        summary[benchmark] = {
            "rows": counter["rows"],
            "rows_with_tools": tool_rows[benchmark],
            "tool_size_histogram": {
                key.split("_")[-1]: value for key, value in sorted(counter.items()) if key.startswith("tools_len")
            },
            "message_count_p50_max": [lengths[len(lengths) // 2] if lengths else 0, lengths[-1] if lengths else 0],
            "role_prefixes": roles[benchmark],
            "first_user_message_heads": first_messages[benchmark],
            "task_ids": task_ids[benchmark],
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", default=POOL)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--max-distinct", type=int, default=MAX_DISTINCT)
    args = parser.parse_args()

    fs, _ = filesystem_for(args.pool)
    with fs.open(args.pool, "rb") as stream:
        parquet = pq.ParquetFile(stream)
        names = parquet.schema_arrow.names
        log.info("pool %s: %s rows, %s row groups", args.pool, parquet.metadata.num_rows, parquet.metadata.num_row_groups)
        log.info("schema: %s", names)

        split_columns = [name for name in names if name in SPLIT_COLUMNS]
        log.info("split candidate columns: %s", split_columns)
        counted = value_counts_pass(parquet, ["SOURCE", *split_columns], args.max_distinct)
        log.info("split counts done: %d sources", len(counted["rows"]))

        detail_columns = [
            name
            for name in ("SOURCE", "TASK_ID", "TASK", "ENVIRONMENT", "ENVIRONMENT_FILES", "HARNESS", *split_columns)
            if name in names
        ]
        detail = detail_pass(parquet, detail_columns)
        log.info("detail pass done")

        ricardo: dict[str, Any] = {}
        if "messages" in names or "tools" in names:
            ricardo = ricardo_pass(parquet, names)
            log.info("ricardo pass done: %s", sorted(ricardo))

    report: dict[str, Any] = {
        "pool": args.pool,
        "rows": parquet.metadata.num_rows,
        "schema": names,
        "split_columns": split_columns,
        "sources": {},
        "ricardo": ricardo,
    }
    env_stats = detail["env_stats"]
    lengths = detail["lengths"]
    samples = detail["samples"]
    env_samples = detail["env_samples"]
    for source, count in sorted(counted["rows"].items()):
        source_lengths = sorted(lengths[source]) or [0]
        report["sources"][source] = {
            "rows": count,
            "env_and_harness": dict(sorted(env_stats[source].items())),
            "task_chars_p50_p90_max": [
                source_lengths[len(source_lengths) // 2],
                source_lengths[int(len(source_lengths) * 0.9)],
                source_lengths[-1],
            ],
            "value_counts": {name: dict(counter.most_common(80)) for name, counter in counted["counts"][source].items()},
            "value_counts_overflow": sorted(counted["overflow"][source]),
            "samples": {key: rows for key, rows in sorted(samples[source].items())},
            "env_samples": dict(sorted(env_samples[source].items())),
        }

    payload = json.dumps(report, indent=1, sort_keys=True).encode("utf-8")
    log.info("evidence %d bytes", len(payload))
    with fs.open(args.out, "wb") as out:
        out.write(payload)
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
