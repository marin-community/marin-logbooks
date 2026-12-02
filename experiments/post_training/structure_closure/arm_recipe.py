# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Preregistered structure-closure objectives, without a submission side effect."""

import json
from enum import StrEnum

from marin.rl.skyrl import SkyRLRolePlan, SkyRLTopology
from skyrlrecipe import ContextBudget, SkyRLRecipe
from skyrlrecipe.cuda_graphs import GRUG_SPLITTING_OPS

from experiments.post_training.structure_closure.assets import (
    GPUS_PER_TASK,
    NUM_TASKS,
)


class Arm(StrEnum):
    FTPO = "ftpo"
    MARKER = "marker"


EVAL_SEEDS = (42, 43, 44)
DATA_ROOT = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/data/2026.12.01.v1"


def role_plan() -> SkyRLRolePlan:
    """Reserve the shared-reference policy plus six sixteen-GPU engines."""
    return SkyRLRolePlan(
        entrypoint="taskcompendium",
        colocate_all=False,
        policy_num_nodes=NUM_TASKS,
        policy_num_gpus_per_node=GPUS_PER_TASK,
        train_batch_size=64,
        policy_mini_batch_size=64,
        micro_train_batch_size_per_gpu=1,
        num_inference_engines=6,
        inference_engine_tensor_parallel_size=1,
        inference_engine_pipeline_parallel_size=1,
        inference_engine_data_parallel_size=16,
        inference_engine_expert_parallel_size=16,
        n_samples_per_prompt=1,
    )


def training_recipe(arm: Arm, *, marker_penalty: float | None = None) -> SkyRLRecipe:
    """Build the matched two-update protocol; marker magnitude must be calibrated separately."""
    if arm is Arm.MARKER and marker_penalty not in (0.03, 0.10, 0.30):
        raise ValueError("Arm B requires a train-only calibrated magnitude from the registered grid")
    if arm is Arm.FTPO and marker_penalty is not None:
        raise ValueError("Closure repair refuses marker credit; A+B is deferred")
    geometry = {
        "tensor_model_parallel_size": 1,
        "pipeline_model_parallel_size": 24,
        "context_parallel_size": 1,
        "expert_model_parallel_size": 4,
        "expert_tensor_parallel_size": 1,
        "transformer_config_kwargs": {"bias_activation_fusion": True},
        "logprob_chunk_size": 256,
    }
    algorithm = {
        "policy_loss_type": "ftpo" if arm is Arm.FTPO else "regular",
        "advantage_estimator": "uniform" if arm is Arm.FTPO else "reward",
        "advantage_batch_normalize": arm is Arm.MARKER,
        "group_advantage_min_size": None,
        "rloo_n_filter_zero_reward_groups": False,
        "loss_reduction": "token_mean",
        "think_token_weight": 1,
        "eps_clip_low": 0.2,
        "eps_clip_high": 0.2,
        "use_entropy_loss": False,
        "use_kl_loss": False,
        "use_kl_in_reward": False,
        "off_policy_correction": "none",
        "dynamic_sampling": {"type": None},
    }
    if arm is Arm.FTPO:
        algorithm["ftpo"] = {
            "boundary": "verified_closure_and_continuation",
            "margin": 2,
            "lambda_mse": 0.4,
            "lambda_mse_target": 0.05,
            "tau_mse_target": 0.5,
            "min_p": 0.01,
            "max_chosen_tokens": 20,
            "rejected_balance_strength": 0.3,
            "chosen_balance_strength": 0.5,
            "repair_sft_weight": 1,
        }
    sampling = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "logprobs": 32}
    document = {
        "entrypoint": "taskcompendium",
        "context_budget": (
            ContextBudget(request_window_tokens=32768, max_new_tokens_per_turn=1024, max_turns=1).model_dump()
        ),
        "data": {"kind": "parquet", "shuffle": True},
        "trainer": {
            "strategy": "megatron",
            "flash_attn": True,
            "use_sample_packing": False,
            "batch_builder": "driver",
            "epochs": 1,
            "max_steps": 2,
            "update_epochs_per_batch": 1,
            "micro_forward_batch_size_per_gpu": 1,
            "eval_batch_size": 64,
            "eval_before_train": True,
            "eval_interval": 1,
            "ckpt_interval": 1,
            "hf_save_interval": 2,
            "resume_mode": "none",
            "logger": ["console"],
            "project_name": "mochi-structure-closure",
            "dump_data_batch": True,
            "dump_eval_results": True,
            "algorithm": algorithm,
            "policy": {
                "cuda_allocator_config": "expandable_segments:True",
                "sequence_parallel_size": 1,
                "megatron_config": {
                    **geometry,
                    "transformer_config_kwargs": {
                        **geometry["transformer_config_kwargs"],
                        "grug_checkpoint_cpu_offload": True,
                    },
                    "optimizer_checkpoint_sharding_type": "dp_reshardable",
                    "checkpoint_max_staged_host_bytes": 2**30,
                    "moe_router_replay": True,
                    "memory_profile": {
                        "enabled": True,
                        "max_sequence_length": 32768,
                        "valid_token_counts": [32768],
                        "minimum_headroom_fraction": 0.10,
                    },
                },
                "optimizer_config": {
                    "optimizer": "MuonH",
                    "lr": 1e-5,
                    "weight_decay": 0,
                    "max_grad_norm": 0.5,
                    "num_warmup_steps": 0,
                    "scheduler": "constant_with_warmup",
                    "adam_betas": [0.9, 0.95],
                    "optimizer_kwargs": {
                        "adam_lr": 2.307692307692308e-6,
                        "momentum": 0.95,
                        "nesterov": True,
                        "backend_steps": 5,
                        "epsilon": 1e-8,
                        "muon_epsilon": 1e-8,
                        "offload_momentum": True,
                        "expert_normalization": "all_experts",
                    },
                },
            },
            "ref": {"sequence_parallel_size": 1, "megatron_config": geometry},
            "rollout_buffer": {"max_staleness_steps": 0, "max_in_flight": 64, "batch_policy": "full_batch"},
            "callbacks": [
                {
                    "type": "evaluation",
                    "eval_steps": 1,
                    "eval_before_train": True,
                    "eval_on_train_end": False,
                    "additional_evaluations": {
                        f"repeat{seed}": {
                            "sampling_params": {**sampling, "seed": seed, "skip_special_tokens": False},
                            "n_samples_per_prompt": 1,
                        }
                        for seed in EVAL_SEEDS[1:]
                    },
                },
                {"type": "checkpoint", "save_steps": 1, "save_on_train_end": True},
                {"type": "hf_model_save", "save_steps": 2, "save_on_train_end": True},
            ],
        },
        "generator": {
            "backend": "vllm",
            "run_engines_locally": True,
            "model_dtype": "bfloat16",
            "weight_sync_backend": "nccl",
            "weight_sync_transport": "expert_block",
            "gpu_memory_utilization": 0.75,
            "max_num_seqs": 64,
            "max_num_batched_tokens": 8192,
            "enable_prefix_caching": True,
            "enable_chunked_prefill": True,
            "enforce_eager": False,
            "enable_http_endpoint": False,
            "chat_template_kwargs": {"enable_thinking": True},
            "sampling_params": sampling,
            "eval_sampling_params": {**sampling, "seed": EVAL_SEEDS[0], "skip_special_tokens": False},
            "eval_n_samples_per_prompt": 1,
            "engine_init_kwargs": {
                "logprobs_mode": "raw_logprobs",
                # RunAI distributed defaults otherwise permit unlimited host buffers.
                "model_loader_extra_config": {"distributed": False, "concurrency": 4, "memory_limit": 8 * 2**30},
                "compilation_config": {
                    "mode": 3,
                    "cudagraph_mode": "FULL_AND_PIECEWISE",
                    "splitting_ops": list(GRUG_SPLITTING_OPS),
                },
                "require_cuda_graph_capture": True,
            },
            "trajectory_reward_shaping": {
                "enabled": arm is Arm.MARKER,
                "reasoning_span": {"target": "marker", "penalty": marker_penalty or 0.0},
            },
        },
    }
    plan = role_plan()
    plan.validate(
        SkyRLTopology(num_nodes=plan.num_nodes, gpus_per_node=plan.gpus_per_node, gpu_variant="GB200", role_plan=plan)
    )
    return SkyRLRecipe.from_document(document).with_settings(
        tuple(f"{key}={json.dumps(value)}" for key, value in plan.config_values().items())
    )
