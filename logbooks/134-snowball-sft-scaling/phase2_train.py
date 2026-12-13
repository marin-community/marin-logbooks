# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import the pinned September base and run the reconstructed four-epoch SFT."""

import argparse
import json
import logging
import math

import draccus
import yaml
from haliax import Axis
from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from iris.rpc import job_pb2
from levanter.data.text.datasets import DatasetComponent, LmDataConfig, UrlDatasetSourceConfig, dataset_for_component
from levanter.distributed import DistributedConfig
from levanter.store.cache import TreeCache
from levanter.utils.thread_utils import blocking_wait
from phase2_inputs import BASE, BASE_REVISION, ROOT
from phase2_prepare import CONTEXT, SEED, dataset_format
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.long_loop.sft_runtime.import_hf import ImportConfig, convert
from experiments.post_training.long_loop.sft_runtime.model import GrugModelConfig
from experiments.post_training.long_loop.sft_runtime.optimizer import GrugMoeAdamHConfig
from experiments.post_training.long_loop.sft_runtime.train import GrugRunConfig, run_grug
from experiments.post_training.sft_scaling import RECIPE

BATCH = 64
EPOCHS = 4
RUN_ID = "sftscale134-phase2-snowball-0921-v1"
LOGGER = logging.getLogger(__name__)


def wait_for_inputs() -> None:
    """Wait for both registered sibling roots to release their resources successfully."""
    context = iris_ctx()
    assert context.job_id is not None and context.client is not None
    for name in ("sftscale134-phase2-import-v1", "sftscale134-phase2-prepare-v1"):
        job = JobName.from_wire(f"/{context.job_id.user}/{name}")
        LOGGER.info("Waiting for Phase 2 prerequisite %s", job)
        status = context.client.wait_for_job(job, timeout=math.inf)
        if status.state != job_pb2.JOB_STATE_SUCCEEDED:
            raise RuntimeError(f"Phase 2 prerequisite {job} ended in {job_pb2.JobState.Name(status.state)}")


def model_recipe() -> dict:
    model = yaml.safe_load(RECIPE.read_text())["model"]
    model.update(max_seq_len=CONTEXT, capacity_factor=2.0)
    return model


def import_base(root: StoragePath) -> None:
    receipt = json.loads((root / "base-receipt.json").read_text())
    if (receipt["repo"], receipt["revision"], len(receipt["shards"])) != (BASE, BASE_REVISION, 39):
        raise ValueError("September base receipt does not match the pinned checkpoint")
    DistributedConfig().initialize()
    convert(
        ImportConfig(str(root / "base"), None, draccus.decode(GrugModelConfig, model_recipe()), str(root / "native"))
    )


def training_config(root: StoragePath, steps_per_epoch: int, component: DatasetComponent) -> GrugRunConfig:
    recipe = yaml.safe_load(RECIPE.read_text())
    run_root = root / f"runs/{RUN_ID}"
    recipe["model"] = model_recipe()
    optimizer = GrugMoeAdamHConfig(
        learning_rate=5e-6,
        adam_lr=5e-6,
        beta1=0.9,
        beta2=0.95,
        epsilon=1e-8,
        max_grad_norm=1.0,
        weight_decay=0,
        min_lr_ratio=0.1,
        warmup=0.03,
        lr_schedule="cosine",
    )
    recipe["optimizer"] = {"type": GrugMoeAdamHConfig.get_choice_name(type(optimizer)), **draccus.encode(optimizer)}
    recipe["resources"].update(replicas=16, ram="192GB", target_cluster=None)
    recipe["trainer"].update(gradient_accumulation_steps=4, special_token_lr_multiplier=1.0)
    trainer = recipe["trainer"]["trainer"]
    trainer.update(
        id=RUN_ID,
        seed=SEED,
        initialize_from=str(root / "native/step-0"),
        load_checkpoint=None,
        load_checkpoint_path=None,
        train_batch_size=BATCH,
        num_train_steps=EPOCHS * steps_per_epoch,
        mp="params=float32,compute=bfloat16,output=bfloat16",
        log_jaxprs=False,
        log_xla_hlo=False,
    )
    trainer["progress_watchdog"].update(step_timeout=None, process_timeout=None, startup_timeout=None)
    trainer["checkpointer"].update(
        base_path=str(run_root / "checkpoints"),
        temporary_base_path=str(run_root / "temporary-checkpoints"),
        keep=[{"every": steps_per_epoch}],
    )
    trainer["tracker"].update(id=RUN_ID, name=RUN_ID, project="snowball-sft-scaling")
    recipe.update(eval=None, stop_after_steps=None, native_timing_root=str(run_root / "timing"))
    recipe["data"] = draccus.encode(
        LmDataConfig(
            tokenizer=str(root / "tokenizer"),
            cache_dir=None,
            auto_build_caches=False,
            components={"openswe-v12-native": component},
            train_weights={"openswe-v12-native": 1.0},
            num_validation_sequences={},
            mixture_block_size=2048,
        )
    )
    return draccus.decode(GrugRunConfig, recipe)


def train(root: StoragePath, source_revision: str) -> None:
    proof = json.loads((root / "native/verification.json").read_text())
    if not proof["exact_parity"] or len(proof["tensors"]) != 502:
        raise ValueError("Incomplete September initializer parity proof")
    mix = json.loads((root / "mix-receipt.json").read_text())
    if mix["empty_rows"] or not mix["eligible_tokens"]:
        raise ValueError("Phase 2 cache contains empty documents or no eligible tokens")
    steps_per_epoch = math.ceil(mix["eligible_tokens"] / (BATCH * CONTEXT))
    template = json.loads((root / "tokenizer/tokenizer_config.json").read_text())["chat_template"]
    component = DatasetComponent(
        source=UrlDatasetSourceConfig(train_urls=[], validation_urls=[], cache_dir=mix["cache"]),
        cache_dir=mix["cache"],
        format=dataset_format(template),
        split="train",
    )
    config = training_config(root, steps_per_epoch, component)
    cache = TreeCache.load(
        f"{mix['cache']}/train", component.format.build_preprocessor(config.data.the_tokenizer).output_exemplar
    )
    packed = dataset_for_component(
        component, Axis("position", CONTEXT), cache, eos_id=None, block_cross_document_attention=True, remainder="pad"
    )
    packed_rows = blocking_wait(packed.async_len())
    if packed_rows == 0:
        raise ValueError("Phase 2 packing produced no training sequences")
    run_root = root / f"runs/{RUN_ID}"
    steps = config.trainer.trainer.num_train_steps
    consumption = {
        "source_revision": source_revision,
        "eligible_tokens": mix["eligible_tokens"],
        "eligible_rows": mix["eligible_rows"],
        "nominal_epochs": EPOCHS,
        "updates_per_nominal_epoch": steps_per_epoch,
        "updates": steps,
        "packed_rows": packed_rows,
        "scheduled_packed_row_passes": steps * BATCH / packed_rows,
        "scheduled_positions": steps * BATCH * CONTEXT,
    }
    (run_root / "training-config.json").write_text(json.dumps(draccus.encode(config), indent=2))
    (run_root / "consumption.json").write_text(json.dumps(consumption, indent=2))
    LOGGER.info("Phase 2 training consumption: %s", consumption)
    run_grug(config)
    checkpoint = run_root / f"checkpoints/step-{steps}"
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    if metadata["step"] != steps or metadata.get("is_temporary") is not False:
        raise ValueError("Phase 2 endpoint is not permanent")
    (run_root / "selected.json").write_text(
        json.dumps({"checkpoint": str(checkpoint), "source_revision": source_revision})
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["import", "train"])
    parser.add_argument("--source-revision")
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.stage == "import":
        import_base(StoragePath(ROOT))
    else:
        if not args.source_revision:
            parser.error("--source-revision is required for training")
        wait_for_inputs()
        train(StoragePath(ROOT), args.source_revision)
