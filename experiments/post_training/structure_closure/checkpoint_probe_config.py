# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Construct the native policy-only checkpoint diagnostic configuration."""

from types import SimpleNamespace

from cloud.iris.rl_config_translation import compose_skyrl_config, parse_rl_config
from omegaconf import OmegaConf
from skyrlrecipe import ContextBudget, SkyRLRecipe
from skyrlrecipe.documents import set_path

MODEL_URI = "s3://marin-us-east-08a/marin/models/mochi-sft/hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1"
MODEL_IDENTITY = "sha256:3879f304fff801ffb9421c21027d39fe50adc7503a60523a85d1d97dfe774f78"
MODEL_MANIFEST_SHA256 = "e3147f9f6d1ecd1b1aca40d9f8bf8a4a73eb161960f86beb5d96d1534c1d58ec"
TOKENIZER = "marin-community/marin-tokenizer-tools"
TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
MODEL_LOCAL_PATH = "/tmp/mochi-sc-checkpoint-metadata"
NUM_TASKS = 24
GPUS_PER_TASK = 4
OUTPUT_ROOT = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/qualification/"


def probe_config(output: str):
    """Compose native defaults and the same MuonH/Adam policy used by the arms."""
    if not output.startswith(OUTPUT_ROOT) or output.rstrip("/") == OUTPUT_ROOT.rstrip("/"):
        raise ValueError("Checkpoint probe output must be a fresh qualification prefix")
    geometry = {
        "tensor_model_parallel_size": 1,
        "pipeline_model_parallel_size": 24,
        "context_parallel_size": 1,
        "expert_model_parallel_size": 4,
        "expert_tensor_parallel_size": 1,
        "transformer_config_kwargs": {"grug_checkpoint_cpu_offload": True, "bias_activation_fusion": True},
        "optimizer_checkpoint_sharding_type": "dp_reshardable",
        "checkpoint_max_staged_host_bytes": 2**30,
        "moe_router_replay": True,
        # No forward/backward or max-length qualification is claimed by this storage diagnostic.
        "memory_profile": {"enabled": False},
    }
    document = {
        "entrypoint": "taskcompendium",
        "context_budget": (
            ContextBudget(request_window_tokens=32768, max_new_tokens_per_turn=1024, max_turns=1).model_dump()
        ),
        "data": {"kind": "parquet"},
        "trainer": {
            "strategy": "megatron",
            "flash_attn": True,
            "use_sample_packing": False,
            "batch_builder": "driver",
            "resume_mode": "none",
            "logger": ["console"],
            "algorithm": {
                "policy_loss_type": "regular",
                "advantage_estimator": "reward",
                "loss_reduction": "token_mean",
                "group_advantage_min_size": 1,
                "rloo_n_filter_zero_reward_groups": False,
                "use_kl_loss": False,
                "use_kl_in_reward": False,
                "use_entropy_loss": False,
                "off_policy_correction": "none",
            },
            "policy": {
                "sequence_parallel_size": 1,
                "megatron_config": geometry,
                "optimizer_config": {
                    "optimizer": "MuonH",
                    "lr": 1e-5,
                    "weight_decay": 0.0,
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
            "ref": {
                "sequence_parallel_size": 1,
                "megatron_config": {
                    key: value
                    for key, value in geometry.items()
                    if key
                    not in (
                        "memory_profile",
                        "checkpoint_max_staged_host_bytes",
                        "moe_router_replay",
                        "optimizer_checkpoint_sharding_type",
                    )
                },
            },
            "rollout_buffer": {"max_staleness_steps": 0},
        },
        "generator": {
            "backend": "vllm",
            "run_engines_locally": False,
            "model_dtype": "bfloat16",
            "weight_sync_backend": "nccl",
            "weight_sync_transport": "expert_block",
            "enforce_eager": False,
            "trajectory_reward_shaping": {"enabled": False},
        },
    }
    role_values = {
        "trainer.placement.colocate_all": False,
        "trainer.placement.colocate_policy_ref": True,
        "trainer.placement.policy_num_nodes": NUM_TASKS,
        "trainer.placement.policy_num_gpus_per_node": GPUS_PER_TASK,
        "trainer.placement.ref_num_nodes": NUM_TASKS,
        "trainer.placement.ref_num_gpus_per_node": GPUS_PER_TASK,
        "trainer.train_batch_size": 64,
        "trainer.policy_mini_batch_size": 64,
        "trainer.micro_train_batch_size_per_gpu": 1,
        "generator.num_inference_engines": 5,
        "generator.inference_engine_tensor_parallel_size": 1,
        "generator.inference_engine_pipeline_parallel_size": 1,
        "generator.inference_engine_data_parallel_size": 16,
        "generator.inference_engine_expert_parallel_size": 16,
        "generator.n_samples_per_prompt": 1,
    }
    for key, value in role_values.items():
        set_path(document, key, value)
    recipe = SkyRLRecipe.from_document(document)
    compiled = compose_skyrl_config(
        parse_rl_config(recipe.to_skyrl()),
        {
            "job_name": "mochi-sc-save-export-pp24",
            "num_nodes": NUM_TASKS,
            "gpus_per_node": GPUS_PER_TASK,
            "model_path": MODEL_LOCAL_PATH,
            "model_source_uri": MODEL_URI,
            "model_source_identity": MODEL_IDENTITY,
            "model_revision": None,
            "seed": 42,
            "checkpoint_root": output.rstrip("/") + "/native",
            "export_root": output.rstrip("/") + "/export",
        },
        SimpleNamespace(gpus_per_node=GPUS_PER_TASK),
    ).config
    compiled.trainer.policy.model.tokenizer_path = TOKENIZER
    compiled.trainer.policy.model.tokenizer_revision = TOKENIZER_REVISION
    compiled.trainer.ref.model.tokenizer_path = TOKENIZER
    compiled.trainer.ref.model.tokenizer_revision = TOKENIZER_REVISION
    OmegaConf.resolve(compiled)
    return compiled
