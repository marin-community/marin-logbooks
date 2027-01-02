# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Use the frozen Repair checkpoint as both starting policy and DPO reference."""

import hashlib
from dataclasses import replace

import click
from fray.types import JobTags
from iris.cluster.types import JobCategory
from levanter.data.text.preference import PreferenceChatLmDatasetFormat, PreferenceLmDataConfig
from levanter.main import train_dpo
from levanter.main.train_lm import TrainLmConfig
from marin.execution.lazy import OUT, ArtifactStep, StepContext, apply
from marin.execution.remote import remote
from marin.execution.step_runner import StepRunner
from marin.training.levanter import _apply_env_to_process, _prepare_training_run, resolve_training_env
from marin.training.training import LevanterCheckpoint, TrainDpoOnPodConfig, TrainLmOnPodConfig

from experiments.post_training.capabilities172 import compact_sft, preference_pairs, release_risk, release_worked
from experiments.post_training.snowball_sft import snowball_mesh, snowball_resources
from experiments.sft.launcher import HFModel

ARM = "prefmem"
VERSION = "2027.01.02.2"
DATA_VERSION = "2027.01.02.1"
BATCH = 16
NODES = 8
# Keep 128 positions per context shard. The accepted pairs themselves fit in 512.
TRAIN_LENGTH = NODES * 128
UPDATES = len(preference_pairs.Kind) * preference_pairs.PER_KIND // BATCH


def train_worker(pod: TrainDpoOnPodConfig) -> None:
    """Use Marin's worker setup with the Levanter preference entry point."""
    _, config, env = _prepare_training_run(pod)
    _apply_env_to_process(env)
    train_dpo.main(config)


def train_job(pod: TrainDpoOnPodConfig) -> None:
    """Apply the GPU environment before JAX is imported on each worker."""
    remote(
        train_worker,
        resources=pod.resources,
        env_vars=resolve_training_env(pod.env_vars, pod.resources),
        tags=JobTags(category=JobCategory.TRAINING),
    )(pod)


def preference_config(base: TrainLmOnPodConfig) -> TrainDpoOnPodConfig:
    """Keep the Snowball mesh, optimizer, export and input paths from the training preset."""
    lm = base.train_config
    if not isinstance(lm, TrainLmConfig) or not isinstance(lm.initialize_from_hf, str):
        raise ValueError("Expected a materialized HF initializer")
    components = {k: replace(v, format=PreferenceChatLmDatasetFormat()) for k, v in lm.data.components.items()}
    data = PreferenceLmDataConfig.from_lm_data_config(replace(lm.data, components=components))
    config = train_dpo.TrainDpoConfig(
        data=data,
        trainer=lm.trainer,
        optimizer=lm.optimizer,
        model=lm.model,
        train_seq_len=lm.train_seq_len,
        initialize_from_hf=lm.initialize_from_hf,
        use_hf_model_config=True,
        reference=train_dpo.SeparateReferenceConfig(model_path=lm.initialize_from_hf),
        beta=0.1,
        validation_split_fraction=None,
        hf_save_steps=UPDATES + 1,
        hf_save_dtype=lm.hf_save_dtype,
        hf_generation_eos_token_ids=lm.hf_generation_eos_token_ids,
    )
    return TrainDpoOnPodConfig(
        train_config=config,
        resources=base.resources,
        output_path=base.output_path,
        env_vars={**(base.env_vars or {}), "XLA_CLIENT_MEM_FRACTION": "0.70", "NCCL_MAX_NCHANNELS": "4"},
        auto_build_caches=base.auto_build_caches,
    )


def experiment(initializer: str) -> ArtifactStep[LevanterCheckpoint]:
    """Build one pass over 192 matched preference pairs with a frozen HF reference."""
    if hashlib.sha256(initializer.encode()).hexdigest() != release_risk.INITIALIZER_SHA:
        raise ValueError("Expected the verified Repair step-3 checkpoint")
    digest = preference_pairs.DATA_SHA
    name = f"ih172/release28-preference/{digest}"
    source = ArtifactStep.adopt(f"inputs/{name}", DATA_VERSION, source=f"preference/{digest}", read_only=True)
    data = apply(
        f"documents/{name}", release_worked.stage, version=DATA_VERSION, source=source, digest=digest, output=OUT
    )
    base = compact_sft.training_preset(
        ARM,
        f"ih172/release28-{ARM}/{digest}",
        data,
        version=VERSION,
        seq_len=TRAIN_LENGTH,
        updates=UPDATES,
        learning_rate=5e-7,
    )
    model = base.recipe.model
    if not isinstance(model, HFModel):
        raise TypeError("Expected HFModel")
    recipe = replace(
        base.recipe, batch_size=BATCH, mesh=snowball_mesh(NODES), model=replace(model, model_ref=initializer)
    )
    step = recipe.trained(replace(snowball_resources(NODES), preemptible=True)).step

    def build(ctx: StepContext) -> TrainDpoOnPodConfig:
        return preference_config(step.build_config(ctx))

    return replace(step, build_config=build, run=train_job)


@click.command()
@click.option("--initializer", required=True)
@click.option("--run", is_flag=True)
def train(initializer: str, run: bool):
    StepRunner().run([experiment(initializer).lower()], dry_run=not run)


if __name__ == "__main__":
    train()
