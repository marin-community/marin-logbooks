import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

artifact_dir, pins_path, prior_path = map(Path, sys.argv[1:])
summary = json.loads((artifact_dir / "summary.json").read_text())
lock_bytes = (artifact_dir / "lock.json").read_bytes()
lock = json.loads(lock_bytes)
job_result = json.loads((artifact_dir / "harbor-result.json").read_text())
task_pins = json.loads(pins_path.read_text())["swe100"]["tasks"]
pins = {row["task_id"]: row["content_hash"].removeprefix("sha256:") for row in task_pins}
locked_tasks = Counter(
    (row["task"]["name"], row["task"]["digest"].removeprefix("sha256:")) for row in lock["trials"]
)
trials = summary["trials"]
assert summary["run_id"] == "sftscale134-phase2b-base-v3"
assert hashlib.sha256(lock_bytes).hexdigest() == summary["lock_sha256"]
assert len(pins) == 100 and locked_tasks == {(task, digest): 8 for task, digest in pins.items()}
assert len(trials) == summary["assigned"] == job_result["n_total_trials"] == 800
assert job_result["finished_at"]
assert len({row["result"] for row in trials}) == 800
assert Counter(row["task"] for row in trials) == dict.fromkeys(pins, 8)
assert all(row["score"] in (None, 0, 1) for row in trials)
assert all(len(row["sha256"]) == 64 for row in trials)
assert all(row["result"].startswith(summary["lock"].removesuffix("/lock.json") + "/") for row in trials)
assert summary["reward_available"] == sum(row["score"] is not None for row in trials)
assert summary["errors"] == Counter(row["error"] for row in trials if row["error"])
assert summary["verified_wins_by_error"] == Counter(row["error"] for row in trials if row["error"] and row["score"] == 1)

def metrics(rows, key):
    wins = Counter(row[key] for row in rows if row["score"] == 1)
    return np.array([(wins[task] / 8, wins[task] > 0) for task in sorted(pins)])

current = metrics(trials, "task")
prior = json.loads(prior_path.read_text())["trials"]
assert Counter(row["task_id"] for row in prior) == dict.fromkeys(pins, 8)
previous = metrics(prior, "task_id")
target = np.array([0.193, 0.46])
assert np.allclose(current.mean(axis=0), [summary["pass@1"], summary["pass@8"]])
sample = np.random.default_rng(134).integers(len(pins), size=(10_000, len(pins)))

def bootstrap(rows):
    points = rows.mean(axis=0)
    limits = np.quantile(rows[sample].mean(axis=1), [0.025, 0.975], axis=0).T
    return {label: {"estimate": float(value), "ci95": interval.tolist()} for label, value, interval in zip(
        ("pass@1", "pass@8"), points, limits, strict=True
    )}

missing = Counter(row["task"] for row in trials if row["score"] is None)
passed = {row["task"] for row in trials if row["score"] == 1}
diagnostics = {
    "job_finished_at": job_result["finished_at"],
    "lock_sha256": summary["lock_sha256"],
    "summary_sha256": hashlib.sha256((artifact_dir / "summary.json").read_bytes()).hexdigest(),
    "assigned": len(trials),
    "scored": summary["reward_available"],
    "wins": sum(row["score"] == 1 for row in trials),
    "tasks_solved": len(passed),
    "errors": summary["errors"],
    "wins_by_error": summary["verified_wins_by_error"],
    "base": bootstrap(current),
    "prior_phase2_base_same_denominator": bootstrap(previous),
    "paired_change_from_phase2_base": bootstrap(current - previous),
    "change_from_published_october_reference": (current.mean(axis=0) - target).tolist(),
    "optimistic_bounds_assign_every_missing_attempt_a_win": [
        (sum(row["score"] == 1 for row in trials) + sum(missing.values())) / len(trials),
        len(passed | set(missing)) / len(pins),
    ],
}
print(json.dumps(diagnostics, indent=2))
