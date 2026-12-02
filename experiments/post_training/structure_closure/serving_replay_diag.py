# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the registered, no-generation serving/full-route discriminator."""

import argparse
import json
from pathlib import Path

from finestore.rl.mismatch_probe import ManifestRow
from omegaconf import open_dict
from rigging.filesystem.s3_compat import configure_coreweave_s3
from skyrl_train.mismatch_probe.archive import read_frozen_probe

from experiments.post_training.structure_closure.numerics_diag import ARCHIVE, diagnostic_config

MODULE = "experiments.post_training.structure_closure.serving_replay_diag"


# Pinned36cef9c0 runnerV1 requires the complete canonical attention split set.
V1_SPLITTING_OPS = [
    "vllm::unified_attention_with_output",
    "vllm::unified_mla_attention_with_output",
    "vllm::mamba_mixer2",
    "vllm::mamba_mixer",
    "vllm::short_conv",
    "vllm::qwen4_exp_ple_short_conv",
    "vllm::qwen4_exp_qsa_with_output",
    "vllm::linear_attention",
    "vllm::qwen_gdn_attention_core",
    "vllm::qwen_gdn_attention_core_fused_norm_packed",
    "vllm::gdn_attention_core_xpu",
    "vllm::olmo_hybrid_gdn_full_forward",
    "vllm::sparse_attn_indexer",
    "vllm::rocm_aiter_sparse_attn_indexer",
    "vllm::deepseek_v4_attention",
    "vllm::hpc_rope_norm_forward",
    "vllm::unified_kv_cache_update",
    "vllm::unified_mla_kv_cache_update",
    "vllm::grug_moe_short_conv",
]


def serving_config(output, manifest):
    cfg = diagnostic_config(output, manifest)
    cfg.generator.engine_init_kwargs.compilation_config.splitting_ops = V1_SPLITTING_OPS
    cfg.generator.num_inference_engines = 1
    cfg.generator.enable_prefix_caching = False
    cfg.trainer.model_load_retry.max_retries = 0
    cfg.generator.inference_engine_tensor_parallel_size = 1
    cfg.generator.inference_engine_pipeline_parallel_size = 1
    cfg.generator.inference_engine_data_parallel_size = 16
    cfg.generator.inference_engine_expert_parallel_size = 16
    with open_dict(cfg.generator.engine_init_kwargs):
        cfg.generator.engine_init_kwargs.logits_processors = []
    cfg.generator.engine_init_kwargs.logprobs_mode = "raw_logprobs"
    cfg.generator.engine_init_kwargs.logits_processors = [
        "experiments.post_training.structure_closure.serving_replay_processor:FrozenAnswerAdapter"
    ]
    cfg.generator.engine_init_kwargs.cuda_graph_capture_receipt_uri = output + "/cuda-graph-capture.json"
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--driver", action="store_true")
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--manifest-json", type=Path)
    args = parser.parse_args()
    configure_coreweave_s3()
    manifest = (
        ManifestRow.model_validate_json(args.manifest_json.read_text())
        if args.manifest_json is not None
        else read_frozen_probe(ARCHIVE).manifest
    )
    cfg = serving_config(args.output_prefix, manifest)
    if args.check_config:
        print(
            json.dumps(
                {
                    "gpus": 16,
                    "phases": 4,
                    "new_generations": 0,
                    "optimizer_updates": 0,
                    "ablation": "fresh serving response routes versus full prediction routes",
                }
            )
        )
        return
    from experiments.post_training.structure_closure import (  # noqa: PLC0415 - optional CUDA runtime
        checkpoint_probe_gpu,
        serving_replay_diag_gpu,
    )

    if args.driver:
        serving_replay_diag_gpu.driver(args.output_prefix, cfg)
    else:
        checkpoint_probe_gpu.task(args.output_prefix, module=MODULE, num_tasks=4)


if __name__ == "__main__":
    main()
