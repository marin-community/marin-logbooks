# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Use the frozen preference checkpoint as both starting policy and DPO reference."""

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

from experiments.post_training.capabilities172 import compact_sft, long_preferences, release_worked
from experiments.post_training.snowball_sft import snowball_mesh, snowball_resources
from experiments.sft.launcher import HFModel

ARM = "longpair"
VERSION = "2027.01.02.3"
INITIALIZER_SHA = "55f89f9ef13008bd2adab431bb3438b1220f33e28cf250399f763e47d4d4f8e0"
BATCH = 16
NODES = 8
# Each of the eight context shards receives 128 positions.
TRAIN_LENGTH = long_preferences.SEQUENCE_LENGTH
UPDATES = long_preferences.PAIR_COUNT // BATCH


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
        reference=train_dpo.SeparateReferenceConfig(model_path=lm.initialize_from_hf, verify_initial_weights=True),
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
    """Build one pass over 64 matched preference pairs with a frozen HF reference."""
    if hashlib.sha256(initializer.encode()).hexdigest() != INITIALIZER_SHA:
        raise ValueError("Expected the verified Preference step-11 checkpoint")
    digest = long_preferences.DATA_SHA
    name = f"ih172/release28-{ARM}/{digest}"
    source = ArtifactStep.adopt(f"inputs/{name}", VERSION, source=f"{ARM}/{digest}", read_only=True)
    data = apply(f"documents/{name}", release_worked.stage, version=VERSION, source=source, digest=digest, output=OUT)
    base = compact_sft.training_preset(
        ARM,
        name,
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
