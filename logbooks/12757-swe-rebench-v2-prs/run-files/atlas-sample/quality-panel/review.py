# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the pinned Atlas reviewer with a two-hour Iris serving deadline."""

import os
import sys

from experiments.post_training.task_curation import full_qc, sample_qc
from experiments.post_training.task_curation.judges import require_review_serving_root

full_qc.FULL_QC_JOB_TIMEOUT = full_qc.Duration.from_hours(2)
version = full_qc.SAMPLE_REVIEWER_VERSION
spec = full_qc.local_reviewer(version)
local = spec.endpoint.local
assert version.value.endswith("v6") or version.name == "V6"
assert (local.accelerator.gpu_type, local.accelerator.gpu_count) == ("H100", 8)
assert local.worker_timeout.to_seconds() == 7200
require_review_serving_root(os.environ["REVIEW_CLUSTER"], gpu_type=local.accelerator.gpu_type)
prefix = os.environ["SUPPLEMENT_OUTPUT_ROOT"].rstrip("/")
phase = os.environ["PANEL_PHASE"]
assert phase in {"full", "diagnostic"}
queue = "inventory-v1" if phase == "full" else "inventory-diagnostic-v1"
sys.argv = [
    "sample_qc",
    "--queue",
    f"{prefix}/{queue}/inventory.json",
    "--queue-sha256",
    os.environ["PANEL_DIGEST"],
    "--output-root",
    f"{prefix}/sample-qc-v1",
    "--review-cache",
    f"{prefix}/sample-qc-cache-v1",
    "--priority",
    "interactive",
]
if phase == "full":
    sys.argv.append("--run")
sample_qc.main()
