# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the matched Phase 3 starting dose when the Phase 2 allocation is free."""

import argparse
import json
import logging
import math
from dataclasses import replace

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


def arm_config(arm: str, traces: int, cache: str, destination: StoragePath) -> GrugRunConfig:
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
    run_id = f"sftscale134-phase3-{arm}-n{traces}-v1"
    if not isinstance(trainer.tracker, WandbConfig):
        raise ValueError("Phase 3 uses the same W&B tracker as the Exp1 recipe")
    trainer = replace(
        trainer,
        id=run_id,
        tracker=replace(trainer.tracker, id=run_id, name=run_id),
        checkpointer=replace(
            trainer.checkpointer,
            base_path=str(destination / "checkpoints"),
            temporary_base_path=str(destination / "temporary-checkpoints"),
        ),
    )
    return replace(
        config,
        trainer=replace(config.trainer, trainer=trainer),
        data=replace(config.data, components={arm: component}, train_weights={arm: 1.0}),
        native_timing_root=str(destination / "timing"),
    )


def train_arm(arm: str, source_revision: str) -> None:
    root = StoragePath(ROOT)
    subset = root / f"subsets/{arm}/n{FIRST_DOSE}"
    receipt = json.loads((subset / "receipt.json").read_text())
    if (receipt["source_revision"], receipt["arm"], receipt["selected_traces"]) != (REVISION, arm, FIRST_DOSE):
        raise ValueError(f"Invalid Phase 3 subset identity: {subset}")
    proof = json.loads((StoragePath(INPUTS) / "native/verification.json").read_text())
    if not proof["exact_parity"] or len(proof["tensors"]) != 502:
        raise ValueError("Phase 3 requires the verified 10-05 initializer")
    run_root = root / f"runs/{arm}/n{FIRST_DOSE}"
    (run_root / "training-source.json").write_text(
        json.dumps({"source_revision": source_revision, "subset_receipt": str(subset / "receipt.json")}, indent=2)
    )
    config = arm_config(arm, FIRST_DOSE, receipt["cache"], run_root)
    train_and_record(config, output=str(run_root), cache=receipt["cache"], traces=FIRST_DOSE)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-revision", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    wait_for_capacity_and_inputs()
    for variant in ARMS:
        train_arm(variant, args.source_revision)
