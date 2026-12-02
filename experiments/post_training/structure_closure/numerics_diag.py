# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score the sealed v11 answers with full-route repeats and a frozen reference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from finestore.rl.mismatch_probe import ManifestRow
from omegaconf import OmegaConf
from rigging.filesystem.s3_compat import configure_coreweave_s3
from skyrl_train.dataset.routed_expert_batch import RoutedExpertRows
from skyrl_train.mismatch_probe.archive import read_frozen_probe
from skyrl_train.training_batch import TrainingInputBatch

from experiments.post_training.structure_closure.assets import (
    MODEL_LOCAL_PATH,
    MODEL_URI,
    OUTPUT_ROOT,
    TOKENIZER,
    TOKENIZER_REVISION,
)

ARCHIVE = (
    "s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/runs/" "qualification/2026.12.02.11/mismatch"
)
PROBE_HASH = "sha256:ce53711f797e8f06210e8817e4a56fa3c35153c7b6bde59174b09e252a0c892d"
NUM_TASKS = 2
GPUS_PER_TASK = 4
PIPELINE_SIZE = 2
EXPERT_SIZE = 4
TIMEOUT_SECONDS = 8 * 3600
MAX_OUTPUT_BYTES = 16 * 2**30
MODULE = "experiments.post_training.structure_closure.numerics_diag"


def diagnostic_config(output: str, manifest: ManifestRow):
    if not output.startswith(OUTPUT_ROOT + "numerics-diag-"):
        raise ValueError("Numerical diagnostic needs its own fresh regional prefix")
    if manifest.probe_hash != PROBE_HASH or manifest.archive != ARCHIVE or manifest.starting_global_step != 0:
        raise ValueError("Numerical diagnostic must use the sealed v11 panel at step0")
    cfg = OmegaConf.create(json.loads(manifest.config_json))
    if cfg.trainer.policy.model.source_uri != MODEL_URI or cfg.generator.enforce_eager or not cfg.trainer.bf16:
        raise ValueError("The sealed model, BF16 and graph settings must remain intact")
    if cfg.trainer.micro_forward_batch_size_per_gpu != 1:
        raise ValueError("Full-route tracing requires the original microbatch1")
    cfg.trainer.export_path = output
    cfg.trainer.gradient_checkpointing = False
    cfg.trainer.placement.policy_num_nodes = NUM_TASKS
    cfg.trainer.placement.ref_num_nodes = NUM_TASKS
    for role in (cfg.trainer.policy, cfg.trainer.ref):
        role.megatron_config.pipeline_model_parallel_size = PIPELINE_SIZE
        role.megatron_config.expert_model_parallel_size = EXPERT_SIZE
        role.megatron_config.transformer_config_kwargs.grug_checkpoint_cpu_offload = False
        role.model.path = MODEL_LOCAL_PATH
        role.model.revision = None
        role.model.tokenizer_path = TOKENIZER
        role.model.tokenizer_revision = TOKENIZER_REVISION
    # This uses no training, serving, optimizer, cache or checkpoint creation.
    # Disabling recomputation is required for forward-only construction.
    cfg.trainer.policy.megatron_config.memory_profile.enabled = False
    OmegaConf.resolve(cfg)
    return cfg


def frozen_batch(probes, pad_token: int, *, response_replay: bool):
    prompt_width = max(len(row.prompt_token_ids) for row in probes)
    response_width = max(len(row.vllm_output_ids) for row in probes)
    sequences = torch.full((len(probes), prompt_width + response_width), pad_token, dtype=torch.long)
    attention = torch.zeros_like(sequences, dtype=torch.bool)
    routes = []
    for index, row in enumerate(probes):
        start = prompt_width - len(row.prompt_token_ids)
        end = prompt_width + len(row.vllm_output_ids)
        sequences[index, start:end] = torch.tensor(row.prompt_token_ids + row.vllm_output_ids)
        attention[index, start:end] = True
        captured = np.frombuffer(row.routed_experts, dtype=row.routed_experts_dtype).reshape(row.routed_experts_shape)
        routes.append(captured.copy() if response_replay else np.zeros_like(captured))
    batch = TrainingInputBatch(
        {
            "sequences": sequences,
            "attention_mask": attention,
            "diagnostic_positions": torch.arange(len(probes)).unsqueeze(1),
        },
        routed_expert_rows=RoutedExpertRows(tuple(routes), response_width, 384),
    )
    batch.metadata = {"response_length": response_width, "global_step": 0}
    return batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--manifest-json", type=Path)
    parser.add_argument("--driver", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()
    manifest = (
        ManifestRow.model_validate_json(args.manifest_json.read_text())
        if args.manifest_json is not None
        else read_frozen_probe(ARCHIVE).manifest
    )
    cfg = diagnostic_config(args.output_prefix, manifest)
    if args.check_config:
        print(
            json.dumps(
                {
                    "gpus": NUM_TASKS * GPUS_PER_TASK,
                    "pipeline": PIPELINE_SIZE,
                    "expert_parallel": EXPERT_SIZE,
                    "tensor_parallel": cfg.trainer.policy.megatron_config.tensor_model_parallel_size,
                    "reference_replay_baseline": cfg.trainer.ref.megatron_config.moe_router_replay,
                    "timeout_seconds": TIMEOUT_SECONDS,
                    "new_generations": 0,
                    "optimizer_updates": 0,
                }
            )
        )
        return
    from experiments.post_training.structure_closure import (  # noqa: PLC0415 - optional CUDA runtime
        checkpoint_probe_gpu,
        numerics_diag_gpu,
    )

    if args.driver:
        numerics_diag_gpu.driver(args.output_prefix, cfg)
    else:
        checkpoint_probe_gpu.task(args.output_prefix, module=MODULE, num_tasks=NUM_TASKS)


if __name__ == "__main__":
    main()
