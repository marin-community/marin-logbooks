# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read finished mini-suite runs into JSON with the scoring code that the evaluation dashboard uses.

The run records leave their metric fields empty; ``benchmark_scores`` derives them from the archived grades.
"""

import argparse
import concurrent.futures
import json

from evalrecords.records import read_record
from evalrecords.rollout_results import benchmark_scores
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3


def read(run: str) -> list[dict]:
    record = read_record(f"{run}/record.json")
    return [
        {
            "benchmark": name,
            "metric": scores.protocol.primary_metric,
            "metrics": scores.metrics,
            "coverage": scores.coverage.model_dump(mode="json"),
            "trials": [[*map(str, key), *value] for key, value in scores.primary_trials.items()],
        }
        for name, scores in benchmark_scores(ReadView(record.results_path), include_trials=True).items()
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="Run folders, each holding a record.json.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        found = dict(zip(args.runs, pool.map(read, args.runs), strict=True))
    with open(args.output, "w") as stream:
        json.dump(found, stream)
