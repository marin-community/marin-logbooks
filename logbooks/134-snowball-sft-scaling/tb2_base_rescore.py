# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reaggregate the archived first-pass n0 TB2 scores for the requested cohort."""

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3

LANE = Path(__file__).parent
BASE_SEAL = "s3://marin-rno2a/marin/experiments/sftscale134/evals/seals-v1/n0.json"
EXCLUDED_TASK = "vulnerable-secret"
ATTEMPTS = 3


def main() -> None:
    configure_coreweave_s3()
    source = conditional_object(BASE_SEAL).read()
    if source is None:
        raise FileNotFoundError(BASE_SEAL)
    seal = json.loads(source.data)
    cohort = json.loads((LANE / "cohorts.json").read_text())["tb2"]
    if len(cohort) != 89 or len(set(cohort)) != 89 or EXCLUDED_TASK not in cohort:
        raise ValueError("The frozen TB2 task roster differs from the expected 89 tasks")
    trials = [row for row in seal["trials"] if row["benchmark"] == "tb2"]
    counts = Counter(row["task_id"] for row in trials)
    identities = {(row["task_id"], row["trial"]) for row in trials}
    if (
        seal["traces"] != 0
        or counts != {task: ATTEMPTS for task in cohort}
        or len(identities) != len(trials)
        or sum(row["score"] is not None for row in trials) != seal["benchmarks"]["tb2"]["scored"]
    ):
        raise ValueError("The archived TB2 trial rows do not reconcile with the frozen base seal")

    scores = [row["score"] for row in trials if row["task_id"] != EXCLUDED_TASK and row["score"] is not None]
    task_count = len(cohort) - 1
    report = {
        "tb2_base_archive": BASE_SEAL,
        "source_sha256": hashlib.sha256(source.data).hexdigest(),
        "base_sealed_at": seal["sealed_at"],
        "read_at": datetime.now(UTC).isoformat(),
        "excluded_task": EXCLUDED_TASK,
        "tasks": task_count,
        "assigned": task_count * ATTEMPTS,
        "scored": len(scores),
        "score": fmean(scores),
    }
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
