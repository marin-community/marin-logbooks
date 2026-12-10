# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Estimate task-family admission costs from a prior exact-cohort timing receipt."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from cohort_makespan import freeze_turns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--copies", type=int, required=True)
    parser.add_argument("--calibration-copies", type=int, required=True)
    parser.add_argument("--namespace", required=True)
    args = parser.parse_args()
    if not 0 < args.calibration_copies < args.copies:
        parser.error("calibration copies must be positive and less than the total copies")

    turns, cohort = freeze_turns(args.bundle, args.copies, args.namespace)
    result = json.loads(args.receipt.read_text())
    if result["cohort_sha256"] != cohort["cohort_sha256"]:
        raise ValueError("The prior receipt belongs to a different cohort")
    requests = {entry["request_id"]: entry for entry in result["requests"]}
    if requests.keys() != {turn.request_id for turn in turns}:
        raise ValueError("The prior receipt does not contain the exact request set")

    spans = {}
    for turn in turns:
        if int(turn.root.split("/", 1)[0]) >= args.calibration_copies:
            continue
        entry = requests[turn.request_id]
        start, end = spans.get(turn.root, (float("inf"), 0.0))
        spans[turn.root] = min(start, entry["sent_seconds"]), max(end, entry["completed_seconds"])

    durations = defaultdict(list)
    for root, (start, end) in spans.items():
        durations[root.split("/", 1)[1]].append(end - start)
    hints = {family: median(samples) for family, samples in durations.items()}
    args.output.write_text(json.dumps(hints, indent=2, sort_keys=True) + "\n")
    print(f"Estimated {len(hints)} task families from {args.calibration_copies} prior copies per family")


if __name__ == "__main__":
    main()
