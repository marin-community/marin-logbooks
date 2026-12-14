# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit as an explicit command from the pinned Phase 2 evaluation workspace."""

import argparse
import math
import runpy
import sys
from pathlib import Path

from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from rigging.secrets import require_secret

LANE = Path("logbooks/134-snowball-sft-scaling")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sft", "score"))
    parser.add_argument("--wait-for-training", action="store_true")
    parser.add_argument("--eos-repaired", action="store_true")
    args = parser.parse_args()
    context = iris_ctx()
    assert context.job_id is not None and context.client is not None
    export = JobName.from_wire(f"/{context.job_id.user}/sftscale134-phase2-export-cpu-v2")
    print(f"Waiting for the registered export {export}", flush=True)
    context.client.job(export).wait(timeout=math.inf, raise_on_failure=True)
    if args.stage == "sft":
        require_secret("DAYTONA_API_KEY")
    if args.wait_for_training:
        prefix = f"/{context.job_id.user}/sftscale134-phase3-train-"
        for job in context.client.active_job_names_for_prefix(prefix):
            if "/grug-train-" in str(job):
                print(f"Waiting for interactive H100s to clear: {job}", flush=True)
                context.client.job(job).wait(timeout=math.inf, raise_on_failure=False)
    script = LANE / ("phase2_evaluate.py" if args.stage == "sft" else "phase2_scores.py")
    sys.path.insert(0, str(LANE))
    sys.argv = [str(script), "sft"] if args.stage == "sft" else [str(script)]
    if args.eos_repaired:
        sys.argv.extend(["--eos-repaired"] if args.stage == "sft" else ["--sft-version", "v3"])
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
