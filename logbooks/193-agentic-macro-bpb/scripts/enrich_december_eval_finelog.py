# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Enrich december_eval_paired.json with Finelog GPU-hour accounting (#193 Phase 4 / COORD-1820).

Queries Finelog (`marin-cw`, table `iris.controller_db__jobs`) for every inference and eval Iris job ID
recorded inside the 90 FineStore `record.json` archives extracted by `extract_december_eval_paired.py`,
deduplicates shared inference servers per checkpoint, and computes the exact Agent-6 eval interval union
(`[min(eval_started_at), max(eval_finished_at)]` clamped to the parent inference server window).

When an individual eval job row is absent from Finelog (1 of 145 jobs in the sealed Phase 4 dataset:
`mochi-sft-400407` `tb2` eval job), the parent inference server's wall-clock span is retained as a
conservative upper bound for that benchmark.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import subprocess
from typing import Any


def _parse_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def _interval_union_seconds(intervals: list[tuple[float, float]]) -> float:
    valid = sorted((a, b) for a, b in intervals if b > a)
    if not valid:
        return 0.0
    total = 0.0
    cur_s, cur_e = valid[0]
    for s, e in valid[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def query_finelog_jobs(job_ids: list[str], *, env: str = "marin-cw") -> dict[str, dict[str, Any]]:
    if not job_ids:
        return {}
    quoted = ", ".join(f"'{jid}'" for jid in sorted(set(job_ids)))
    sql = (
        'SELECT job_id, "cluster", state, '
        "min(started_at) AS started_at, max(finished_at) AS finished_at, max(num_tasks) AS num_tasks "
        'FROM "iris.controller_db__jobs" '
        f"WHERE job_id IN ({quoted}) "
        'GROUP BY job_id, "cluster", state'
    )
    out = subprocess.check_output(
        ["uv", "run", "finelog", "query", "--env", env, "--format", "json", sql],
        text=True,
    )
    rows = json.loads(out)
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        jid = row["job_id"]
        t0 = _parse_iso(row.get("started_at"))
        t1 = _parse_iso(row.get("finished_at"))
        if t0 is None or t1 is None:
            continue
        prev = by_id.get(jid)
        if prev is None or (t1 - t0) > (prev["t1"] - prev["t0"]):
            by_id[jid] = {
                "job_id": jid,
                "cluster": row.get("cluster"),
                "state": row.get("state"),
                "t0": t0,
                "t1": t1,
                "wall_seconds": round(max(0.0, t1 - t0), 1),
                "num_tasks": row.get("num_tasks"),
            }
    return by_id


def enrich_paired_eval_doc(doc: dict[str, Any], finelog_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    for cdata in doc["checkpoints"].values():
        inf_groups: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        for bench, brec in cdata.get("benchmarks", {}).items():
            jobs = brec.get("jobs") or {}
            inf_id = jobs.get("inference")
            eval_id = jobs.get("eval")
            cost = brec.setdefault("cost", {})
            tot_gpus = int(cost.get("total_gpus") or 0)
            inf_row = finelog_by_id.get(inf_id) if inf_id else None
            eval_row = finelog_by_id.get(eval_id) if eval_id else None
            if inf_row is not None:
                cost["wall_seconds"] = inf_row["wall_seconds"]
                cost["timing_source"] = "finelog.inference_job"
                cost["gpu_hours_raw_job"] = round(inf_row["wall_seconds"] * tot_gpus / 3600.0, 4) if tot_gpus else None
                cost["finelog_cluster"] = inf_row["cluster"]
            if eval_row is not None:
                cost["eval_wall_seconds"] = eval_row["wall_seconds"]
            if inf_id:
                inf_groups[inf_id].append((bench, brec))

        unique_inf: dict[str, dict[str, Any]] = {}
        total_union_gh = 0.0
        total_raw_inf_gh = 0.0
        n_timed = 0
        for inf_id, items in inf_groups.items():
            inf_row = finelog_by_id.get(inf_id)
            if inf_row is None:
                continue
            tot_gpus = int(items[0][1].get("cost", {}).get("total_gpus") or 0)
            eval_intervals: list[tuple[float, float]] = []
            benches: list[str] = []
            missing_eval = False
            for bench, brec in items:
                benches.append(bench)
                ev_id = (brec.get("jobs") or {}).get("eval")
                ev_row = finelog_by_id.get(ev_id) if ev_id else None
                if ev_row is not None:
                    eval_intervals.append((max(inf_row["t0"], ev_row["t0"]), min(inf_row["t1"], ev_row["t1"])))
                else:
                    missing_eval = True
            # If any eval job on this shared server is absent from Finelog, fall back to full inference wall span.
            union_s = inf_row["wall_seconds"] if (missing_eval or not eval_intervals) else round(_interval_union_seconds(eval_intervals), 1)
            raw_gh = round(inf_row["wall_seconds"] * tot_gpus / 3600.0, 3) if tot_gpus else 0.0
            union_gh = round(union_s * tot_gpus / 3600.0, 3) if tot_gpus else 0.0
            unique_inf[inf_id] = {
                "wall_seconds": inf_row["wall_seconds"],
                "total_gpus": tot_gpus,
                "gpu_hours": raw_gh,
                "ag6_eval_union_seconds": union_s,
                "ag6_eval_union_gpu_hours": union_gh,
                "benchmarks": benches,
            }
            total_union_gh += union_gh
            total_raw_inf_gh += raw_gh
            n_timed += len(benches)

        cdata["unique_inference_jobs"] = unique_inf
        cdata["total_agent6_gpu_hours"] = round(total_union_gh, 3) if unique_inf else None
        cdata["total_inference_job_gpu_hours"] = round(total_raw_inf_gh, 3) if unique_inf else None
        cdata["n_benchmarks_with_timing"] = n_timed
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich december_eval_paired.json with Finelog GPU-hours (#193 Phase 4).")
    parser.add_argument("--input", required=True, help="Path to raw december_eval_paired.json from extract_december_eval_paired.py")
    parser.add_argument("--output", required=True, help="Output path for Finelog-enriched JSON")
    parser.add_argument("--finelog-env", default="marin-cw")
    args = parser.parse_args()

    doc = json.loads(Path(args.input).read_text())
    job_ids: list[str] = []
    for cdata in doc["checkpoints"].values():
        for brec in cdata.get("benchmarks", {}).values():
            jobs = brec.get("jobs") or {}
            for k in ("inference", "eval"):
                if jobs.get(k):
                    job_ids.append(jobs[k])
    finelog_by_id = query_finelog_jobs(job_ids, env=args.finelog_env)
    enriched = enrich_paired_eval_doc(doc, finelog_by_id)
    Path(args.output).write_text(json.dumps(enriched, indent=2) + "\n")
    print(f"Matched {len(finelog_by_id)}/{len(set(job_ids))} unique Finelog jobs; wrote {args.output}")


if __name__ == "__main__":
    main()
