# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export the verified permanent endpoint of one Phase 3 model."""

import argparse
import json
import math
import os

from fray.current_client import current_client
from fray.types import Entrypoint, JobRequest, ResourceConfig, create_environment
from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from phase3_inputs import ROOT
from phase3_train import DOSES
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.post_training.long_loop.sft_runtime.export_writer import read_base_eos_ids
from experiments.post_training.sft_scaling import INPUTS, export_model


def export(arm: str, size: str) -> None:
    root = StoragePath(ROOT)
    run = root / f"runs/{arm}/n{size}"
    step = math.ceil(DOSES[arm][size] / 200)
    checkpoint = run / f"checkpoints/step-{step}"
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    selected = json.loads((run / "selected.json").read_text())
    source = json.loads((run / "training-source.json").read_text())
    if (
        selected["checkpoint"] != str(checkpoint)
        or selected["digest"] != digest(metadata)
        or metadata["step"] != step
        or metadata.get("is_temporary") is not False
    ):
        raise ValueError(f"Expected verified permanent Phase 3 step {step}: {checkpoint}")
    destination = root / f"exports/{arm}/n{size}/hf"
    export_model(str(checkpoint), source["source_revision"], str(destination))
    if read_base_eos_ids(destination) != read_base_eos_ids(StoragePath(INPUTS) / "base"):
        raise ValueError(f"Phase 3 export EOS differs from the October base: {destination}")


def dispatch_after_training(arm: str, size: str) -> None:
    """Allocate the large CPU worker after the permanent checkpoint is ready."""
    context = iris_ctx()
    assert context.job_id is not None and context.client is not None
    name = JobName.from_wire(f"/{context.job_id.user}/sftscale134-phase3-train-{arm}-n{size}-v3")
    context.client.job(name).wait(timeout=math.inf, raise_on_failure=True)
    request = JobRequest(
        name="export-cpu",
        entrypoint=Entrypoint.from_binary("python", ["logbooks/134-snowball-sft-scaling/phase3_export.py", arm, size]),
        resources=ResourceConfig(cpu=32, ram="512GB", disk="32GB"),
        environment=create_environment(
            extras=["cpu"],
            env_vars={"JAX_PLATFORMS": "cpu", "PYTHONPATH": os.environ["PYTHONPATH"]},
        ),
        max_task_failures=0,
    )
    current_client().submit(request).wait(raise_on_failure=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=DOSES)
    parser.add_argument("size")
    parser.add_argument("--after-training", action="store_true")
    args = parser.parse_args()
    if args.size not in DOSES[args.arm]:
        parser.error(f"Unknown dose: {args.arm}/{args.size}")
    configure_coreweave_s3()
    if args.after_training:
        dispatch_after_training(args.arm, args.size)
    else:
        export(args.arm, args.size)
