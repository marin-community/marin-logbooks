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

LANE = Path("logbooks/134-snowball-sft-scaling")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sft", "score"))
    args = parser.parse_args()
    context = iris_ctx()
    assert context.job_id is not None and context.client is not None
    export = JobName.from_wire(f"/{context.job_id.user}/sftscale134-phase2-export-cpu-v2")
    print(f"Waiting for the registered export {export}", flush=True)
    context.client.job(export).wait(timeout=math.inf, raise_on_failure=True)
    script = LANE / ("phase2_evaluate.py" if args.stage == "sft" else "phase2_scores.py")
    sys.path.insert(0, str(LANE))
    sys.argv = [str(script), "sft"] if args.stage == "sft" else [str(script)]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
