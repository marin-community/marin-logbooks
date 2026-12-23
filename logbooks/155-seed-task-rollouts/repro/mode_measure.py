#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure Ricardo Stage 3's benchmark splits and the rollout fleet's shard state (#155 mode audit).

The filtered pool keeps a normalized schema, so Ricardo's upstream ``benchmark`` column is not in the
pool parquet: ``TASK_ID`` is ``ricardo_stage_3:<orig_idx>`` where ``orig_idx`` is the row's index in the
upstream scan of ``ricdomolm/deepseek-synthetic``. This job re-runs that exact scan and joins the
benchmark label back onto the kept pool rows, then samples the upstream ``task_id`` for each split so a
split can be matched to an Atlas or Harbor task.

It also surveys the shard side: the v2 shard manifest's per-source shard counts and, from the object
store, which shards have already started (any archived attempt), which is what the manifest fix must
leave alone.

Runs as an in-region Iris CPU job next to the pool (cw-rno2a) with the HF secret.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import re
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from rigging.filesystem.buckets import filesystem_for
from rigging.secrets import get_secret

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("mode_measure")

PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
POOL = f"{PREFIX}/seed_tasks.filtered.v3.parquet"
SHARDS = f"{PREFIX}/shards.parquet"
OUT = f"{PREFIX}/mode_audit/measure.json"

RICARDO = "Ricardo Stage 3"
RICARDO_REPO = "ricdomolm/deepseek-synthetic"
RICARDO_REVISION = "68135eb233746d430197a9cc2da295a4e4409857"
PROMPT_COLUMNS = ("prompt", "instruction", "question", "messages", "input", "text")


def ricardo_pool_ids(fs: Any) -> dict[int, str]:
    """Kept pool rows of Ricardo Stage 3 as ``orig_idx -> TASK_ID``."""
    kept: dict[int, str] = {}
    with fs.open(POOL, "rb") as stream:
        parquet = pq.ParquetFile(stream)
        for batch in parquet.iter_batches(batch_size=16384, columns=["SOURCE", "TASK_ID"]):
            sources = batch.column(0).to_pylist()
            ids = batch.column(1).to_pylist()
            for source, task_id in zip(sources, ids, strict=True):
                if source == RICARDO:
                    kept[int(task_id.split(":", 1)[1])] = task_id
    log.info("pool keeps %d Ricardo rows", len(kept))
    return kept


def ricardo_splits(kept: dict[int, str], token: str | None) -> dict[str, Any]:
    api = HfApi()
    files = sorted(
        name
        for name in api.list_repo_files(RICARDO_REPO, repo_type="dataset", revision=RICARDO_REVISION)
        if name.endswith(".parquet")
    )
    log.info("Ricardo Stage 3: %d parquet files", len(files))
    kept_by_benchmark: dict[str, list[str]] = collections.defaultdict(list)
    upstream_ids: dict[str, list[str]] = collections.defaultdict(list)
    tools_by_benchmark: collections.Counter[str] = collections.Counter()
    messages_by_benchmark: collections.Counter[str] = collections.Counter()
    total_by_benchmark: collections.Counter[str] = collections.Counter()
    seen = 0
    for index, name in enumerate(files):
        local = hf_hub_download(RICARDO_REPO, name, repo_type="dataset", revision=RICARDO_REVISION, token=token)
        parquet = pq.ParquetFile(local)
        columns = [column for column in parquet.schema_arrow.names if column in ("benchmark", "messages", "tools", "task_id", "id")]
        prompt_column = next((column for column in PROMPT_COLUMNS if column in parquet.schema_arrow.names), None)
        if prompt_column is None:
            raise ValueError(f"{name} has no prompt column: {parquet.schema_arrow.names}")
        for batch in parquet.iter_batches(batch_size=8192, columns=list(dict.fromkeys([prompt_column, *columns]))):
            for row in batch.to_pylist():
                text = row.get(prompt_column)
                if isinstance(text, list):
                    joined = "\n\n".join(str(m.get("content", "")) for m in text if isinstance(m, dict) and m.get("role") == "user").strip()
                    if not joined:
                        joined = "\n\n".join(str(m.get("content", "")) for m in text if isinstance(m, dict)).strip()
                else:
                    joined = str(text or "").strip()
                if len(joined) < 10:
                    continue
                benchmark = str(row.get("benchmark") or "none")
                total_by_benchmark[benchmark] += 1
                if row.get("tools"):
                    tools_by_benchmark[benchmark] += 1
                if row.get("messages"):
                    messages_by_benchmark[benchmark] += 1
                pool_id = kept.get(seen)
                if pool_id is not None:
                    kept_by_benchmark[benchmark].append(pool_id)
                    if len(upstream_ids[benchmark]) < 8:
                        upstream_ids[benchmark].append(str(row.get("task_id") or row.get("id")))
                seen += 1
        log.info("scanned %d/%d files, %d rows", index + 1, len(files), seen)
        try:
            import os

            os.unlink(local)
        except OSError:
            pass
    if seen != 333378:
        log.warning("upstream scan counted %d rows; the pool build recorded 333378", seen)
    summary = {}
    for benchmark in sorted(kept_by_benchmark):
        summary[benchmark] = {
            "kept_rows": len(kept_by_benchmark[benchmark]),
            "upstream_rows": total_by_benchmark[benchmark],
            "rows_with_tools": tools_by_benchmark[benchmark],
            "rows_with_messages": messages_by_benchmark[benchmark],
            "upstream_task_ids": upstream_ids[benchmark],
            "pool_task_ids": kept_by_benchmark[benchmark][:8],
        }
    return {"scanned_rows": seen, "splits": summary}


def shard_survey(fs: Any) -> dict[str, Any]:
    with fs.open(SHARDS, "rb") as stream:
        table = pq.read_table(
            stream,
            columns=["shard_id", "source", "source_slug", "agentic", "harness", "runner", "region", "pass", "n_tasks", "teacher"],
        )
    rows = table.to_pylist()
    by_source: dict[str, dict[str, Any]] = {}
    for row in rows:
        entry = by_source.setdefault(
            row["source"],
            {"slug": row["source_slug"], "agentic": row["agentic"], "shards": 0, "tasks": 0, "harness": collections.Counter(), "runner": collections.Counter(), "passes": collections.Counter()},
        )
        entry["shards"] += 1
        entry["tasks"] += row["n_tasks"]
        entry["harness"][row["harness"]] += 1
        entry["runner"][row["runner"]] += 1
        entry["passes"][row["pass"]] += 1
    for entry in by_source.values():
        entry["harness"] = dict(entry["harness"])
        entry["runner"] = dict(entry["runner"])
        entry["passes"] = dict(sorted(entry["passes"].items()))
    return {"shards": len(rows), "tasks": sum(row["n_tasks"] for row in rows), "sources": by_source}


SHARD_ID_PATTERN = re.compile(
    r"(p\d+-[A-Za-z0-9_.\-]+__(?:[A-Za-z0-9_.\-]+)__[a-z]+__[A-Za-z0-9_.\-]+__\d{3})"
)


def fleet_survey(fs: Any, prefix: str, limit: int = 3000000) -> dict[str, Any]:
    """Objects under one runner prefix, grouped by top directory, and the shard ids that already have one."""
    by_top: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"objects": 0, "bytes": 0})
    shards: dict[str, list[str]] = collections.defaultdict(list)
    total = 0
    for path, info in fs.find(prefix, detail=True).items():
        total += 1
        if total > limit:
            raise RuntimeError(f"refusing to walk more than {limit} objects under {prefix}")
        relative = path[len(prefix):].lstrip("/")
        parts = relative.split("/")
        top = parts[0] if len(parts) > 1 else "<root>"
        by_top[top]["objects"] += 1
        by_top[top]["bytes"] += int(info.get("size") or 0)
        match = SHARD_ID_PATTERN.search(relative)
        if match:
            shards[match.group(1)].append(relative)
    return {
        "objects": total,
        "by_top": dict(sorted(by_top.items())),
        "shards_with_objects": sorted(shards),
        "shard_object_samples": {shard: paths[:4] for shard, paths in sorted(shards.items())[:12]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--skip-ricardo", action="store_true")
    parser.add_argument("--skip-survey", action="store_true")
    args = parser.parse_args()

    fs, _ = filesystem_for(PREFIX)
    report: dict[str, Any] = {"pool": POOL}
    if not args.skip_ricardo:
        kept = ricardo_pool_ids(fs)
        report["ricardo"] = ricardo_splits(kept, get_secret("HF_TOKEN"))
    if not args.skip_survey:
        report["shards_manifest"] = shard_survey(fs)
        report["nonagentic_prefix"] = fleet_survey(fs, f"{PREFIX}/nonagentic")
        report["agentic_prefix"] = fleet_survey(fs, f"{PREFIX}/agentic")
    payload = json.dumps(report, indent=1, sort_keys=True).encode("utf-8")
    log.info("measure report %d bytes", len(payload))
    with fs.open(args.out, "wb") as stream:
        stream.write(payload)
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
