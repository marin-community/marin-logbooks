# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Compute task-by-task paired SWE-100 differences: lr435 vs orig n10000 and vs v9."""

import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

LR435_DIR = (
    "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-lr435-v1/"
    "sftscale134-repro-lr435-swe100-v1-swe100-f014841a36e655ddb04bc7f08472b7bf"
)
V9_ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/evals-repro-v9-v1"
ORIG_ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/evals-eos-v1"


def _find_trial_files(run_dir: StoragePath) -> list[StoragePath]:
    for pat in ("results/harbor_jobs/*/*/result.json", "results/*/result.json", "*/*/result.json"):
        matches = list((run_dir / pat).glob())
        if matches:
            return matches
    return []


def _parse_trial(path: StoragePath) -> tuple[str, float | None, str | None] | None:
    try:
        d = json.loads(path.read_text())
    except Exception:
        return None
    task = d.get("task_name") or path.parent.name.split("__")[0]
    exc = (d.get("exception_info") or {}).get("exception_type")
    vr = d.get("verifier_result") or {}
    rewards = vr.get("rewards") or {}
    reward = None
    if "reward" in rewards and rewards["reward"] is not None:
        reward = float(rewards["reward"])
    elif rewards:
        val = next(iter(rewards.values()))
        if val is not None:
            reward = float(val)
    return task, reward, exc


def _load_run(run_dir: StoragePath) -> dict:
    files = _find_trial_files(run_dir)
    by_task: dict[str, list[float]] = defaultdict(list)
    timeouts = 0
    scored = 0
    with ThreadPoolExecutor(max_workers=32) as pool:
        for row in pool.map(_parse_trial, files):
            if row is None:
                continue
            task, reward, exc = row
            if exc == "AgentTimeoutError":
                timeouts += 1
            if reward is not None:
                by_task[task].append(reward)
                scored += 1
    rec_path = run_dir / "record.json"
    rec = json.loads(rec_path.read_text()) if rec_path.exists() else None
    return {
        "run_dir": str(run_dir),
        "n_files": len(files),
        "scored": scored,
        "solved": sum(v for vs in by_task.values() for v in vs),
        "timeouts": timeouts,
        "by_task": {k: float(np.mean(v)) for k, v in by_task.items()},
        "record_metrics": rec.get("metrics") if rec else None,
    }


def _paired(a: dict[str, float], b: dict[str, float]) -> dict:
    common = sorted(set(a) & set(b))
    diffs = np.array([a[t] - b[t] for t in common], dtype=np.float64)
    mean_diff = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
    rng = np.random.default_rng(134)
    idx = rng.integers(0, len(diffs), size=(10_000, len(diffs)))
    ci = np.quantile(diffs[idx].mean(axis=1), (0.025, 0.975))
    return {
        "n_paired_tasks": len(common),
        "mean_a_pct": round(100.0 * float(np.mean([a[t] for t in common])), 2),
        "mean_b_pct": round(100.0 * float(np.mean([b[t] for t in common])), 2),
        "paired_diff_pp": round(100.0 * mean_diff, 2),
        "se_pp": round(100.0 * se, 2),
        "ci95_normal_pp": [round(100.0 * (mean_diff - 1.96 * se), 2), round(100.0 * (mean_diff + 1.96 * se), 2)],
        "ci95_boot_pp": [round(100.0 * float(ci[0]), 2), round(100.0 * float(ci[1]), 2)],
        "a_gt_b_tasks": int(np.sum(diffs > 1e-9)),
        "b_gt_a_tasks": int(np.sum(diffs < -1e-9)),
        "tied_tasks": int(np.sum(np.abs(diffs) <= 1e-9)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        res = _paired({"t1": 1.0, "t2": 0.0, "t3": 0.5}, {"t1": 0.5, "t2": 0.0, "t3": 0.5})
        print(json.dumps({"dry_run": True, "sample_paired": res}, indent=2))
        return
    configure_coreweave_s3()
    v9_dirs = sorted(
        StoragePath(str(p)) for p in StoragePath(V9_ROOT).ls() if "-swe100-" in StoragePath(str(p)).name
    )
    orig_dirs = sorted(
        StoragePath(str(p))
        for p in StoragePath(ORIG_ROOT).ls()
        if "-n10000-" in StoragePath(str(p)).name and "-swe100-" in StoragePath(str(p)).name
    )
    lr435 = _load_run(StoragePath(LR435_DIR))
    v9 = _load_run(v9_dirs[-1])
    orig = _load_run(orig_dirs[-1])
    out = {
        "lr435": {k: v for k, v in lr435.items() if k != "by_task"},
        "orig_n10000": {k: v for k, v in orig.items() if k != "by_task"},
        "v9": {k: v for k, v in v9.items() if k != "by_task"},
        "paired_lr435_minus_orig": _paired(lr435["by_task"], orig["by_task"]),
        "paired_lr435_minus_v9": _paired(lr435["by_task"], v9["by_task"]),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
