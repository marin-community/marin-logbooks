# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run matched Phase 3 doses from the verified October initializer."""

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import replace

from fray.current_client import current_client
from fray.types import Entrypoint, JobRequest, ResourceConfig, create_environment
from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from levanter.data.text.datasets import DatasetComponent, UrlDatasetSourceConfig
from levanter.tracker.wandb import WandbConfig
from phase3_inputs import REVISION, ROOT
from phase3_prepare import ARMS, chat_format
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.long_loop.sft_runtime.train import GrugRunConfig
from experiments.post_training.sft_scaling import INPUTS, PACK, train_and_record, training_config

LOGGER = logging.getLogger(__name__)
FIRST_DOSE = 1000
DOSES = {
    "pooled": {"1000": 1000, "3162": 3162, "10000": 10000, "31623": 31623, "max": 91630},
    "deepswe": {"1000": 1000, "3162": 3162, "max": 6177},
}
CONTINUATION = (
    ("pooled", "3162"),
    ("deepswe", "3162"),
    ("pooled", "10000"),
    ("deepswe", "max"),
    ("pooled", "31623"),
    ("pooled", "max"),
)


def wait_for_capacity_and_inputs() -> None:
    """Wait for the previous 128-H100 root and both zero-GPU cache roots."""
    context = iris_ctx()
    assert context.job_id is not None and context.client is not None
    user = context.job_id.user
    for arm in ARMS:
        name = JobName.from_wire(f"/{user}/sftscale134-phase3-prepare-{arm}-n{FIRST_DOSE}-v1")
        LOGGER.info("Waiting for Phase 3 cache %s", name)
        context.client.job(name).wait(timeout=math.inf, raise_on_failure=True)
    prefix = f"/{user}/sftscale134-phase2-train-"
    while active := context.client.active_job_names_for_prefix(prefix):
        for name in active:
            LOGGER.info("Waiting for the Phase 2 interactive allocation to clear: %s", name)
            context.client.job(name).wait(timeout=math.inf, raise_on_failure=False)


def arm_config(arm: str, traces: int, cache: str, destination: StoragePath, *, launch_version: str) -> GrugRunConfig:
    """Apply the fixed Exp1 recipe to an already-tokenized Phase 3 arm."""
    config = training_config(traces, cache)
    component = DatasetComponent(
        source=UrlDatasetSourceConfig(train_urls=[], validation_urls=[], cache_dir=cache),
        cache_dir=cache,
        format=chat_format(),
        pack=PACK,
        split="train",
    )
    trainer = config.trainer.trainer
    restored_topology = launch_version == "v3"
    nodes = 16 if traces == FIRST_DOSE or restored_topology else 8
    run_id = f"sftscale134-phase3-{arm}-n{traces}-{'v3' if restored_topology else 'v1'}"
    temporary = "temporary-checkpoints-v3" if restored_topology else "temporary-checkpoints"
    if not isinstance(trainer.tracker, WandbConfig):
        raise ValueError("Phase 3 uses the same W&B tracker as the Exp1 recipe")
    trainer = replace(
        trainer,
        id=run_id,
        tracker=replace(trainer.tracker, id=run_id, name=run_id),
        checkpointer=replace(
            trainer.checkpointer,
            base_path=str(destination / "checkpoints"),
            temporary_base_path=str(destination / temporary),
        ),
    )
    return replace(
        config,
        resources=replace(config.resources, replicas=nodes),
        trainer=replace(
            config.trainer,
            trainer=trainer,
            gradient_accumulation_steps=config.trainer.gradient_accumulation_steps * config.resources.replicas // nodes,
        ),
        data=replace(config.data, components={arm: component}, train_weights={arm: 1.0}),
        native_timing_root=str(destination / "timing"),
    )


def train_arm(arm: str, size: str, source_revision: str, *, launch_version: str) -> None:
    configure_coreweave_s3()
    traces = DOSES[arm][size]
    root = StoragePath(ROOT)
    subset = root / f"subsets/{arm}/n{size}"
    receipt = json.loads((subset / "receipt.json").read_text())
    if (receipt["source_revision"], receipt["arm"], receipt["selected_traces"]) != (REVISION, arm, traces):
        raise ValueError(f"Invalid Phase 3 subset identity: {subset}")
    proof = json.loads((StoragePath(INPUTS) / "native/verification.json").read_text())
    if not proof["exact_parity"] or len(proof["tensors"]) != 502:
        raise ValueError("Phase 3 requires the verified 10-05 initializer")
    run_root = root / f"runs/{arm}/n{size}"
    (run_root / "training-source.json").write_text(
        json.dumps({"source_revision": source_revision, "subset_receipt": str(subset / "receipt.json")}, indent=2)
    )
    config = arm_config(arm, traces, receipt["cache"], run_root, launch_version=launch_version)
    train_and_record(config, output=str(run_root), cache=receipt["cache"], traces=traces)


def wait_for_full_training_allocation() -> None:
    """Allow the proven 128-H100 configuration only after lane interactive serving and exports release."""
    context = iris_ctx()
    assert context.job_id is not None and context.client is not None
    for suffix in ("phase2-eval-", "phase3-export-"):
        prefix = f"/{context.job_id.user}/sftscale134-{suffix}"
        while active := context.client.active_job_names_for_prefix(prefix):
            for job in active:
                LOGGER.info("Waiting for interactive resources to clear: %s", job)
                context.client.job(job).wait(timeout=math.inf, raise_on_failure=False)


def dispatch_after_dependencies(arm: str, size: str, source_revision: str, launch_version: str) -> None:
    """Mint standard storage grants at arm start, independently of the waiting root's age."""
    env = {
        key: os.environ[key]
        for key in ("HF_TOKEN", "MARIN_PREFIX", "MARIN_TEMP_PREFIX", "IRIS_PORT_JAX", "PYTHONPATH")
        if key in os.environ
    }
    command = ["logbooks/134-snowball-sft-scaling/phase3_train.py", "--source-revision", source_revision]
    command.extend(("--dose", arm, size, "--launch-version", launch_version, "--dispatch-ready"))
    request = JobRequest(
        name="dispatch-ready-dose",
        entrypoint=Entrypoint.from_binary("python", command),
        resources=ResourceConfig(cpu=4, ram="8GB", disk="16GB"),
        environment=create_environment(extras=["cpu"], env_vars=env),
        max_task_failures=0,
    )
    current_client().submit(request).wait(raise_on_failure=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--dose", nargs=2, metavar=("ARM", "SIZE"))
    parser.add_argument("--launch-version", choices=("v1", "v2", "v3"), default="v1")
    parser.add_argument("--previous-training-job", help="Iris job ID of a resubmitted predecessor")
    parser.add_argument("--dispatch-ready", action="store_true")
    args = parser.parse_args()
    if args.dose is None:
        wait_for_capacity_and_inputs()
        for variant in ARMS:
            train_arm(variant, str(FIRST_DOSE), args.source_revision, launch_version="v1")
    else:
        arm, size = args.dose
        if (arm, size) not in CONTINUATION:
            parser.error(f"Unknown continuation dose: {arm}/{size}")
        if args.dispatch_ready:
            train_arm(arm, size, args.source_revision, launch_version=args.launch_version)
            sys.exit(0)
        context = iris_ctx()
        assert context.job_id is not None and context.client is not None
        cache_job = JobName.from_wire(f"/{context.job_id.user}/sftscale134-phase3-prepare-{arm}-n{size}-v1")
        LOGGER.info("Waiting for Phase 3 cache %s", cache_job)
        context.client.job(cache_job).wait(timeout=math.inf, raise_on_failure=True)
        position = CONTINUATION.index((arm, size))
        if position:
            previous_arm, previous_size = CONTINUATION[position - 1]
            previous_name = f"sftscale134-phase3-train-{previous_arm}-n{previous_size}-{args.launch_version}"
            previous = JobName.from_wire(args.previous_training_job or f"/{context.job_id.user}/{previous_name}")
            LOGGER.info("Waiting for the previous Phase 3 interactive allocation: %s", previous)
            context.client.job(previous).wait(timeout=math.inf, raise_on_failure=True)
        if args.launch_version == "v3":
            wait_for_full_training_allocation()
            dispatch_after_dependencies(arm, size, args.source_revision, args.launch_version)
        else:
            train_arm(arm, size, args.source_revision, launch_version=args.launch_version)
