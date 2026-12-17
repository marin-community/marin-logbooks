# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Read-only status snapshot for running and finished #134 Harbor evals on S3."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

TARGETS: tuple[tuple[str, str, int], ...] = (
    ("bf16-aime", "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-bf16-v1", 180),
    ("bf16-swe100", "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-bf16-v1", 300),
    ("bf16-tb2", "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-bf16-v1", 267),
    ("lr435-aime", "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-lr435-v1", 180),
    ("lr435-swe100", "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-lr435-v1", 300),
    ("lr435-tb2", "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-lr435-v1", 267),
    ("v9-tb2", "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-v9-v1", 267),
)
PHASE2B_ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/phase2b-v1"


def _parse_trial(path: StoragePath) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except Exception:
        return None
    exc = data.get("exception_info") or {}
    exc_type = exc.get("exception_type")
    vr = data.get("verifier_result") or {}
    rewards = vr.get("rewards") or {}
    reward = None
    if "reward" in rewards and rewards["reward"] is not None:
        reward = float(rewards["reward"])
    elif rewards:
        val = next(iter(rewards.values()))
        if val is not None:
            reward = float(val)
    return {
        "reward": reward,
        "exc_type": exc_type,
        "started_at": data.get("started_at"),
        "finished_at": data.get("finished_at"),
    }


def _find_trial_files(run_dir: StoragePath) -> list[StoragePath]:
    for pattern in ("harbor_output/*/*/result.json", "results/*/result.json", "*/*/result.json", "*/result.json"):
        matches = list((run_dir / pattern).glob())
        if matches:
            return matches
    return []


def _summarize_trials(files: list[StoragePath], total: int) -> dict:
    with ThreadPoolExecutor(max_workers=min(32, max(1, len(files)))) as pool:
        rows = [r for r in pool.map(_parse_trial, files) if r is not None]
    scored = [r for r in rows if r["reward"] is not None]
    solved = sum(r["reward"] for r in scored)
    timeouts = sum(1 for r in rows if r["exc_type"] == "AgentTimeoutError")
    other_errs: dict[str, int] = {}
    for r in rows:
        et = r["exc_type"]
        if et and et != "AgentTimeoutError":
            other_errs[et] = other_errs.get(et, 0) + 1
    fin_times = sorted(t for r in rows if (t := r["finished_at"]))
    return {
        "done": len(rows),
        "total": total,
        "scored": len(scored),
        "solved": round(solved, 4),
        "score_pct": round(100.0 * solved / len(scored), 2) if scored else None,
        "timeouts": timeouts,
        "other_errs": other_errs,
        "first_finished": fin_times[0] if fin_times else None,
        "last_finished": fin_times[-1] if fin_times else None,
    }


def inspect_run_dir(run_dir: StoragePath, total: int) -> dict:
    rec_path = run_dir / "record.json"
    if rec_path.exists():
        rec = json.loads(rec_path.read_text())
        return {
            "final": True,
            "status": rec.get("status"),
            "metrics": rec.get("metrics"),
            "run_dir": str(run_dir),
        }
    files = _find_trial_files(run_dir)
    out = _summarize_trials(files, total)
    out["final"] = False
    out["run_dir"] = str(run_dir)
    return out


def run_snapshot() -> dict:
    results: dict[str, dict] = {}
    root_cache: dict[str, list[StoragePath]] = {}
    for label, root_url, total in TARGETS:
        if root_url not in root_cache:
            root_cache[root_url] = [StoragePath(str(p)) for p in StoragePath(root_url).ls()]
        bench = label.split("-", 1)[1]
        matches = sorted(
            (p for p in root_cache[root_url] if f"-{bench}-" in p.name and p.name != "groups"),
            key=lambda p: p.name,
        )
        if not matches:
            results[label] = {"error": f"no matching dir in {root_url}"}
            continue
        results[label] = inspect_run_dir(matches[-1], total)

    # Phase 2b seed0
    p2b = StoragePath(PHASE2B_ROOT)
    p2b_entries = [StoragePath(str(p)) for p in p2b.ls()]
    seed0_dirs = [p for p in p2b_entries if "seed0" in p.name or "eval" in p.name]
    p2b_files: list[StoragePath] = []
    p2b_run_dir = p2b
    for d in seed0_dirs:
        if "sft" in d.name and "seed0" in d.name:
            p2b_run_dir = d
            p2b_files = _find_trial_files(d)
            if p2b_files:
                break
    if not p2b_files:
        for pat in (
            "*sft*seed0*/*/*/result.json",
            "*sft*seed0*/*/result.json",
            "*seed0*/*/*/result.json",
            "*seed0*/*/result.json",
        ):
            p2b_files = list((p2b / pat).glob())
            if p2b_files:
                break
    p2b_rec = p2b_run_dir / "record.json"
    if p2b_rec.exists():
        rec = json.loads(p2b_rec.read_text())
        results["phase2b-seed0"] = {"final": True, "status": rec.get("status"), "metrics": rec.get("metrics")}
    else:
        out = _summarize_trials(p2b_files, 800)
        out["final"] = False
        out["run_dir"] = str(p2b_run_dir)
        out["p2b_top_entries"] = [p.name for p in p2b_entries]
        results["phase2b-seed0"] = out

    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "evals": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps({"dry_run": True, "targets": [t[0] for t in TARGETS] + ["phase2b-seed0"]}, indent=2))
        return
    configure_coreweave_s3()
    print(json.dumps(run_snapshot(), indent=2))


if __name__ == "__main__":
    main()
