# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Supervise ordinal evidence selection on the frozen Mochi .744 RL policy."""

import click
import yaml
from marin.execution.build_context import resolve_version
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.experiment.namespacing import user_owned_name
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import (
    IRIS_HUB_CLUSTER_CONFIG,
    ArtifactDataSource,
    ArtifactHfModel,
    IrisSkyRLExecution,
    SkyRLRetentionPolicy,
    SkyRLRolePlan,
    SkyRLRun,
    SkyRLSpec,
    SkyRLTopology,
    skyrl_step,
)
from skyrlrecipe import ContextBudget, RecipePatch, sections
from skyrlrecipe.declared import CheckpointCallback, HFModelSaveCallback

from experiments.post_training.mochi_assets import MOCHI_TOKENIZER_REVISION, MOCHI_TOKENIZER_URI
from experiments.post_training.mochi_selection_data import MAX_COMPLETION, MAX_SEQUENCE, SEED, TRAIN_FILE, write_dataset

CLUSTER = "cw-us-east-08a"
BASE_MANIFEST = "711cd043337cf3c2cfbeb825073610d9d5594e1dfc8aadfce1ec9497aa81e411"
TRAIN_ROWS = 12_288
TRAIN_BATCH = 128
DEFAULT_UPDATES = 64


def build_sft(model_uri: str, racks: int, updates: int) -> ArtifactStep[SkyRLRun]:
    """Build the bounded trainer-only job with a terminal Hugging Face export."""
    role = SkyRLRolePlan(
        colocate_all=False,
        policy_num_nodes=16 * racks,
        policy_num_gpus_per_node=4,
        num_inference_engines=0,
        inference_engine_tensor_parallel_size=1,
        inference_engine_pipeline_parallel_size=1,
        inference_engine_data_parallel_size=1,
        inference_engine_expert_parallel_size=1,
        train_batch_size=TRAIN_BATCH,
        policy_mini_batch_size=TRAIN_BATCH,
        micro_train_batch_size_per_gpu=1,
        n_samples_per_prompt=2,
        entrypoint="standard",
    )
    name = user_owned_name("mochi-selection-sft")
    version = resolve_version(name, None)
    train_data = apply(
        user_owned_name("datasets/mochi-selection-sft"),
        write_dataset,
        version="2026.12.02",
        output=OUT,
        count=TRAIN_ROWS,
        seed=SEED,
        tokenizer_name=MOCHI_TOKENIZER_URI,
        tokenizer_revision=MOCHI_TOKENIZER_REVISION,
    )
    model = ArtifactHfModel(
        ArtifactStep.adopt(
            user_owned_name("models/mochi-shape1-744-step50"),
            "2026.11.30.744",
            model_uri,
            config={"manifest_sha256": BASE_MANIFEST},
            read_only=True,
        ),
        tokenizer_uri=MOCHI_TOKENIZER_URI,
        tokenizer_revision=MOCHI_TOKENIZER_REVISION,
        relative_path="",
    )
    recipe = RecipePatch(
        context_budget=ContextBudget(
            request_window_tokens=MAX_SEQUENCE, max_new_tokens_per_turn=MAX_COMPLETION, max_turns=1
        ),
        data=sections.Data(kind="parquet", shuffle=True, preference_pair_format="tokenized", val_data=()),
        environment=sections.Environment(env_class="preference_pair"),
        trainer=sections.Trainer(
            strategy="megatron",
            max_steps=updates,
            epochs=1,
            use_sample_packing=True,
            flash_attn=True,
            resume_mode="none",
            project_name="marin-mochi-sft",
            logger=("console", "records", "wandb"),
            micro_forward_batch_size_per_gpu=role.micro_train_batch_size_per_gpu,
            enable_db_registration=False,
            eval_before_train=False,
            evaluation_runner="training",
            callbacks=(
                CheckpointCallback(type="checkpoint", save_steps=updates, save_on_train_end=True),
                HFModelSaveCallback(type="hf_model_save", save_steps=-1, save_on_train_end=True),
            ),
            algorithm=sections.Algorithm(
                advantage_estimator="uniform",
                policy_loss_type="sft",
                loss_reduction="token_mean",
                use_kl_loss=False,
                use_kl_in_reward=False,
                off_policy_correction="none",
            ),
            rollout_buffer=sections.RolloutBuffer(
                max_staleness_steps=0, max_in_flight=role.train_batch_size, batch_policy="full_batch"
            ),
            policy=sections.Policy(
                optimizer_config=sections.PolicyOptimizerConfig(
                    optimizer="MuonH",
                    lr=1e-5,
                    weight_decay=0.0,
                    max_grad_norm=1.0,
                    adam_betas=(0.9, 0.95),
                    optimizer_kwargs={
                        "adam_lr": 2.307692307692308e-6,
                        "offload_momentum": True,
                        "expert_normalization": "all_experts",
                    },
                ),
                megatron_config=sections.PolicyMegatronConfig(
                    tensor_model_parallel_size=1,
                    pipeline_model_parallel_size=16,
                    context_parallel_size=4,
                    expert_model_parallel_size=4,
                    expert_tensor_parallel_size=1,
                    optimizer_checkpoint_sharding_type="dp_reshardable",
                    transformer_config_kwargs={"bias_activation_fusion": True, "grug_checkpoint_cpu_offload": True},
                ),
            ),
        ),
        generator=sections.Generator(
            backend="vllm",
            run_engines_locally=True,
            trajectory_reward_shaping=sections.TrajectoryRewardShaping(enabled=False),
        ),
        extra_env={
            "NCCL_NET": "IB",
            "NCCL_IB_DISABLE": "0",
            "NCCL_IB_HCA": "ibp",
            "NCCL_SOCKET_FAMILY": "AF_INET",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
    )
    spec = SkyRLSpec(
        name=name,
        version=version,
        model_name="mochi",
        config_yaml=yaml.safe_dump(recipe.to_skyrl(), sort_keys=False),
        model=model,
        train_data=(ArtifactDataSource(train_data, relative_path=TRAIN_FILE),),
        validation_data=(),
        topology=SkyRLTopology(role.num_nodes, role.gpus_per_node, "GB200", role),
        retention=SkyRLRetentionPolicy(resume_checkpoint_count=1),
        seed=SEED,
    )
    execution = IrisSkyRLExecution(
        cluster=CLUSTER,
        cluster_config=f"lib/iris/config/{CLUSTER}.yaml",
        cpu=120,
        memory="890GB",
        disk="2TB",
        priority="batch",
        max_retries=0,
        target_cluster=CLUSTER,
        parent_cluster_config=IRIS_HUB_CLUSTER_CONFIG,
        coordinator_timeout_hours=12,
        wandb_entity="marin-community",
        job_timeout_seconds=14400,
    )
    return skyrl_step(spec, execution, export_hf=True)


@click.command(help=__doc__)
@click.option("--racks", type=click.IntRange(2, 4), default=2, show_default=True)
@click.option("--updates", type=click.IntRange(1, DEFAULT_UPDATES), default=DEFAULT_UPDATES, show_default=True)
@click.option("--model-uri", required=True, help="Sealed Mochi RL .744 step 50 Hugging Face export.")
@rl_build_options
def main(model_uri: str, racks: int, updates: int) -> ArtifactStep[SkyRLRun]:
    return build_sft(model_uri, racks, updates)


if __name__ == "__main__":
    main()
