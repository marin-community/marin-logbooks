# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Collect authoritative Harbor verdicts in-region, checking the frozen task locks."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from analyze import SIZES, TRIALS, Trial, analyze
from evalrecords.records import read_record
from marin.evaluation.harbor.driver_config import preflight_harbor_configs
from marin.evaluation.harbor.runner import _read_trial
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

ROOT = Path(__file__).parent
RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals"
DESTINATION = "s3://marin-rno2a/marin/experiments/sftscale134/analysis-v1"


def collect() -> None:
    configure_coreweave_s3()
    cohorts = json.loads((ROOT / "cohorts.json").read_text())
    pins = json.loads((ROOT / "task-pins.json").read_text())
    eval_pins = json.loads((ROOT / "eval-pins.json").read_text())
    names = tuple(cohorts)
    configs = preflight_harbor_configs([(ROOT / f"harbor/{name}.yaml", {}) for name in names], judge_model=None)
    policies = dict(zip(names, configs, strict=True))
    output_rows = []
    evidence = []
    for traces in SIZES:
        receipt = json.loads((StoragePath(RECORDS) / f"receipts/n{traces}.json").read_text())
        for benchmark in names:
            record_path = receipt["records"][benchmark]
            record = read_record(record_path)
            root = StoragePath(record.results_path)
            locks = tuple((root / "harbor_jobs/*/lock.json").glob())
            if len(locks) != 1:
                raise ValueError(f"Expected one Harbor job lock: {record_path}")
            lock = json.loads(locks[0].read_text())
            expected_hashes = {t["task_id"]: t["content_hash"].removeprefix("sha256:") for t in pins[benchmark]["tasks"]}
            locked = defaultdict(list)
            for trial in lock["trials"]:
                task = trial["task"]
                locked[task["name"]].append(task["digest"].removeprefix("sha256:"))
            if set(locked) != set(cohorts[benchmark]):
                raise ValueError("Runtime task population differs from the frozen cohort")
            for task, hashes in locked.items():
                if len(hashes) != TRIALS or any(h != expected_hashes[task] for h in hashes):
                    raise ValueError(f"Runtime task content/repetitions changed: {benchmark}/{task}")
            found = defaultdict(list)
            for result_path in (root / "harbor_jobs/*/*/result.json").glob():
                raw = json.loads(result_path.read_text())
                task_id = Path(raw["config"]["task"]["path"]).name
                if task_id not in locked:
                    raise ValueError("Runtime trial is outside the frozen task population")
                if (
                    raw["agent_info"]["name"] != "terminus-2"
                    or raw["agent_info"]["version"] != eval_pins["terminus2_version"]
                ):
                    raise ValueError("Runtime agent identity differs from the frozen harness")
                verdict = _read_trial(result_path, policies[benchmark].error_taxonomy)
                found[task_id].append((raw["trial_name"], verdict.reward if verdict.scored else None))
            for task_id in cohorts[benchmark]:
                trials = sorted(found[task_id])
                if len(trials) > TRIALS or len({name for name, _ in trials}) != len(trials):
                    raise ValueError("Duplicate authoritative trial; resolve retries before analysis")
                for repeat, (_, score) in enumerate(trials):
                    output_rows.append(Trial(traces, benchmark, task_id, repeat, score))
            evidence.append(
                {
                    "traces": traces,
                    "benchmark": benchmark,
                    "record": record_path,
                    "harbor_lock": str(locks[0]),
                    "found_trials": sum(map(len, found.values())),
                }
            )
    report = analyze(output_rows, cohorts)
    report["evidence"] = evidence
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (StoragePath(DESTINATION) / "summary.json").write_text(payload)
    # Store per-trial scores and identities only; raw traces remain at their original roots.
    normalized = "\n".join(json.dumps(row.__dict__, sort_keys=True) for row in output_rows) + "\n"
    (StoragePath(DESTINATION) / "trial-scores.jsonl").write_text(normalized)
    print(payload)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    collect()
