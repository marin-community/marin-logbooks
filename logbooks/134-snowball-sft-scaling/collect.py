# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit scaling from the immutable per-model Harbor seals in regional storage."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from analyze import SIZES, TRIALS, Trial, analyze
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

ROOT = Path(__file__).parent
RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals/seals-v1"
DESTINATION = "s3://marin-rno2a/marin/experiments/sftscale134/analysis-v1"
RUNTIME = "harbor @ vendor/harbor#tree=c609798c9a"
MIN_COVERAGE = 0.9


def collect() -> None:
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
        for benchmark, tasks in cohorts.items():
            coverage = seal["benchmarks"][benchmark]
            if coverage["assigned"] != len(tasks) * TRIALS or coverage["scored"] != scored[benchmark]:
                raise ValueError(f"Seal coverage does not match its trial rows: {path}/{benchmark}")
            if scored[benchmark] / coverage["assigned"] < MIN_COVERAGE:
                raise ValueError(f"Seal coverage below threshold: {path}/{benchmark}")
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
    (StoragePath(DESTINATION) / "summary.json").write_text(payload)
    normalized = "\n".join(json.dumps(row.__dict__, sort_keys=True) for row in rows) + "\n"
    (StoragePath(DESTINATION) / "trial-scores.jsonl").write_text(normalized)
    print(payload)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    collect()
