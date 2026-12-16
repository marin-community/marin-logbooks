# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train the October SWE vanilla-SFT arm on the verified September initializer."""

import argparse
import hashlib
import json
import logging
import math
from dataclasses import replace
from datetime import timedelta

import draccus
import numpy as np
from haliax import Axis
from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from levanter.data.text.datasets import DatasetComponent, UrlDatasetSourceConfig, dataset_for_component
from levanter.store.cache import TreeCache
from levanter.tracker.wandb import WandbConfig
from levanter.utils.thread_utils import blocking_wait
from phase2_inputs import ROOT as PHASE2_ROOT
from phase2_train import BATCH
from phase2_train import training_config as phase2_training_config
from phase2b_prepare import CORPUS_VERSION, ROOT, ROWS, TASKS, TOKENIZER, TRAIN_LENGTH, data_format
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.long_loop.sft_runtime.optimizer import GrugMoeAdamHConfig
from experiments.post_training.long_loop.sft_runtime.train import GrugRunConfig, run_grug

STEPS = 760
AUTHOR_UPDATES_PER_PASS = 103
LEARNING_RATE = 3e-4
RUN_NAME = "october-swe-seed-{seed}"
LOGGER = logging.getLogger(__name__)


def run_root(seed: int) -> StoragePath:
    return StoragePath(ROOT) / "runs" / RUN_NAME.format(seed=seed)


def training_config(component: DatasetComponent, seed: int) -> GrugRunConfig:
    """Keep the proven Phase 2 model layout and replace the data and October schedule."""
    config = phase2_training_config(StoragePath(PHASE2_ROOT), AUTHOR_UPDATES_PER_PASS, component)
    run = RUN_NAME.format(seed=seed)
    output = run_root(seed)
    trainer = config.trainer.trainer
    optimizer = config.optimizer
    tracker = trainer.tracker
    if not isinstance(optimizer, GrugMoeAdamHConfig) or not isinstance(tracker, WandbConfig):
        raise ValueError("The Phase 2 trainer must use Grug AdamH and W&B")
    checkpointer = replace(
        trainer.checkpointer,
        base_path=str(output / "checkpoints"),
        temporary_base_path=str(output / "temporary-checkpoints"),
        append_run_id_to_base_path=False,
        save_interval=timedelta(minutes=15),
        keep_last_temporary_checkpoints=2,
        keep=[{"every": AUTHOR_UPDATES_PER_PASS}],
    )
    trainer = replace(
        trainer,
        id=run,
        seed=0,
        num_train_steps=STEPS,
        checkpointer=checkpointer,
        tracker=replace(tracker, id=run, name=run),
    )
    return replace(
        config,
        model=replace(config.model, max_seq_len=TRAIN_LENGTH),
        optimizer=replace(optimizer, learning_rate=LEARNING_RATE, adam_lr=LEARNING_RATE),
        trainer=replace(config.trainer, trainer=trainer, data_seed=seed),
        native_timing_root=str(output / "timing"),
    )


def train(seed: int, source_revision: str) -> None:
    root = StoragePath(ROOT)
    output = run_root(seed)
    parity = json.loads((StoragePath(PHASE2_ROOT) / "native/verification.json").read_text())
    if not parity["exact_parity"] or len(parity["tensors"]) != 502:
        raise ValueError("The September step-0 initializer failed tensor parity")
    corpus = json.loads((root / f"corpus-{CORPUS_VERSION}.json").read_text())
    if (corpus["rows"], corpus["tasks"]) != (ROWS, TASKS):
        raise ValueError("The October corpus does not have the expected row and task counts")
    template = json.loads((StoragePath(TOKENIZER) / "tokenizer_config.json").read_text())["chat_template"]
    if hashlib.sha256(template.encode()).hexdigest() != corpus["template_sha256"]:
        raise ValueError("The October corpus and training tokenizer use different chat templates")
    component = DatasetComponent(
        source=UrlDatasetSourceConfig(train_urls=[], validation_urls=[], cache_dir=corpus["cache"]),
        cache_dir=corpus["cache"],
        format=data_format(template),
        split="train",
    )
    config = training_config(component, seed)
    processor = component.format.build_preprocessor(config.data.the_tokenizer)
    cache = TreeCache.load(f"{corpus['cache']}/train", processor.output_exemplar)
    if len(cache) != ROWS:
        raise ValueError("The October token cache does not match the corpus receipt")
    offsets = blocking_wait(cache.flat_field_document_offsets("input_ids", 0, len(cache)))
    if int(offsets[-1] - offsets[0]) != corpus["tokens"] or int(np.diff(offsets).max()) > TRAIN_LENGTH:
        raise ValueError("The token cache differs from the rendered corpus")
    packed = dataset_for_component(
        component,
        Axis("position", TRAIN_LENGTH),
        cache,
        eos_id=None,
        block_cross_document_attention=True,
        remainder="pad",
    )
    packed_rows = blocking_wait(packed.async_len())
    if not packed_rows:
        raise ValueError("The October corpus packed into zero rows")
    record = {
        "source_revision": source_revision,
        "data_seed": seed,
        "rows": len(cache),
        "tokens": corpus["tokens"],
        "corpus": f"corpus-{CORPUS_VERSION}.json",
        "packed_rows": packed_rows,
        "planned_updates": STEPS,
        "global_batch": BATCH,
        "nominal_epochs": 10,
        "real_packed_passes": STEPS * BATCH / packed_rows,
        "padding_fraction": 1 - corpus["tokens"] / (packed_rows * TRAIN_LENGTH),
    }
    (output / "training-config.json").write_text(json.dumps(draccus.encode(config), indent=2) + "\n")
    (output / "consumption.json").write_text(json.dumps(record, indent=2) + "\n")
    LOGGER.info("October SWE training consumption %s", record)
    checkpoint = output / f"checkpoints/step-{STEPS}"
    metadata_path = checkpoint / "metadata.json"
    if not metadata_path.exists():
        run_grug(config)
    metadata = json.loads(metadata_path.read_text())
    if metadata["step"] != STEPS or metadata.get("is_temporary") is not False:
        raise ValueError("The October endpoint is not a committed permanent checkpoint")
    (output / "selected.json").write_text(json.dumps({"checkpoint": str(checkpoint), **record}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--source-revision", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    context = iris_ctx()
    assert context.job_id is not None and context.client is not None
    prepare = JobName.from_wire(f"/{context.job_id.user}/{args.prepare_root}")
    LOGGER.info("Waiting for the registered corpus job %s", prepare)
    context.client.job(prepare).wait(timeout=math.inf, raise_on_failure=True)
    train(args.seed, args.source_revision)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
