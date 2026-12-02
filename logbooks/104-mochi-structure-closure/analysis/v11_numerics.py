# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regenerate v11's frozen-token report without allocating accelerators.

Run from this research branch with CoreWeave credentials configured. The archive
contains small frozen-probe/score tables; this does not read model checkpoints.
Write the result outside the repository because it includes private provenance.
"""

import argparse
import json
from pathlib import Path

from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.mismatch_probe.report import analyze_archive

ARCHIVE = (
    "s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/runs/" "qualification/2026.12.02.11/mismatch"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    report = analyze_archive(ARCHIVE)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    production = report["comparisons"]["router_replay_vs_generation"]["metrics"]
    passed = production["k3"] <= 0.001 and production["abs_p99"] <= 0.05 and production["abs_max"] <= 0.5
    print(json.dumps({"numerics_pass": passed, "production": production, "output": str(args.output)}))


if __name__ == "__main__":
    main()
