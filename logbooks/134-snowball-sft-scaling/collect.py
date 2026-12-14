# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit scaling from the immutable per-model Harbor seals in regional storage."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from analyze import SIZES, TRIALS, Trial, analyze
from botocore.exceptions import ClientError
from iris.client.client import iris_ctx
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

ROOT = Path(__file__).parent
RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals/seals-v1"
DESTINATION = "s3://marin-rno2a/marin/experiments/sftscale134/analysis-v1"
RUNTIME = "harbor @ vendor/harbor#tree=c609798c9a"
MIN_COVERAGE = 0.9
INSPECTION_SECONDS = 570


def missing_seals(root: StoragePath) -> list[int]:
    missing = []
    for traces in SIZES:
        path = root / f"n{traces}.json"
        try:
            if conditional_object(str(path)).read() is None:
                missing.append(traces)
        except (ClientError, PermissionError) as exc:
            exc.add_note(f"Reading immutable score seal {path}")
            raise
    return missing


def wait_for_seals(watcher_name: str) -> None:
    """Await the registered regional watcher, ending if it exits with missing seals."""
    configure_coreweave_s3()
    context = iris_ctx()
    assert context.job_id is not None and context.client is not None
    watcher = f"/{context.job_id.user}/{watcher_name}"
    root = StoragePath(RECORDS)
    while missing := missing_seals(root):
        active = set(map(str, context.client.active_job_names_for_prefix(watcher)))
        if watcher not in active:
            # The watcher can publish its last seal while the first check is in flight.
            missing = missing_seals(root)
            if missing:
                raise RuntimeError(f"Seal watcher finished with missing model points: {missing}")
            return
        print(json.dumps({"waiting_for_seals": missing}), flush=True)
        time.sleep(INSPECTION_SECONDS)


def collect(destination: str) -> None:
    configure_coreweave_s3()
    cohorts = json.loads((ROOT / "cohorts.json").read_text())
    rows = []
    evidence = []
    for traces in SIZES:
        path = StoragePath(RECORDS) / f"n{traces}.json"
        raw = path.read_bytes()
        seal = json.loads(raw)
        if (seal["traces"], seal["runtime"], seal["min_coverage"]) != (traces, RUNTIME, MIN_COVERAGE):
            raise ValueError(f"Unexpected seal identity: {path}")
        if set(seal["benchmarks"]) != set(cohorts):
            raise ValueError(f"Seal benchmark set differs from the frozen set: {path}")
        scored = Counter(row["benchmark"] for row in seal["trials"] if row["score"] is not None)
        if sum(scored.values()) * 10 < sum(map(len, cohorts.values())) * TRIALS * 9:
            raise ValueError(f"Model-wide seal coverage below threshold: {path}")
        for benchmark, tasks in cohorts.items():
            coverage = seal["benchmarks"][benchmark]
            if coverage["assigned"] != len(tasks) * TRIALS or coverage["scored"] != scored[benchmark]:
                raise ValueError(f"Seal coverage does not match its trial rows: {path}/{benchmark}")
        for row in seal["trials"]:
            if row["traces"] != traces:
                raise ValueError(f"Incorrect model point in seal: {path}")
            rows.append(Trial(traces, row["benchmark"], row["task_id"], row["trial"], row["score"]))
        evidence.append(
            {
                "traces": traces,
                "seal": str(path),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "coverage": seal["benchmarks"],
            }
        )
    report = analyze(rows, cohorts, min_coverage=MIN_COVERAGE)
    report["evidence"] = evidence
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (StoragePath(destination) / "summary.json").write_text(payload)
    normalized = "\n".join(json.dumps(row.__dict__, sort_keys=True) for row in rows) + "\n"
    (StoragePath(destination) / "trial-scores.jsonl").write_text(normalized)
    print(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-seals", action="store_true")
    parser.add_argument("--watcher", default="sftscale134-seal-watch-v1")
    parser.add_argument("--destination", default=DESTINATION)
    args = parser.parse_args()
    if args.wait_for_seals:
        wait_for_seals(args.watcher)
    collect(args.destination)
