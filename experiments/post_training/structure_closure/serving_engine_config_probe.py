# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Construct native V1 engine configs and dispatchers without model workers."""

import argparse
import json
import os

import torch
import vllm
from cloud.iris.task_runtime import _pin_boto3_s3_addressing_style
from finestore.reader import ReadView
from finestore.rl.mismatch_probe import MANIFEST_TABLE, ManifestRow
from marinskyrl.speculative_decoding import runai_model_uri
from omegaconf import OmegaConf
from rigging.filesystem.s3_compat import configure_coreweave_s3
from skyrl_train.config.weight_sync_pause import resolve_weight_sync_pause_policy
from skyrl_train.inference_engines.utils import VLLM_DATA_PARALLEL_MASTER_PORT_COUNT
from skyrl_train.inference_engines.vllm import vllm_engine
from skyrl_train.io import io
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher

from experiments.post_training.structure_closure.assets import MODEL_URI, TOKENIZER, TOKENIZER_REVISION
from experiments.post_training.structure_closure.numerics_diag import ARCHIVE
from experiments.post_training.structure_closure.serving_replay_diag import serving_config


class ConfigurationComplete(Exception):
    """Stop construction before AsyncLLMEngine or any model worker starts."""


def native_config(cfg):
    reports = []

    def inspect_config(engine_args, stat_loggers, data_parallel_master_ports):
        native = engine_args.create_engine_config()
        compilation = native.compilation_config
        CudagraphDispatcher(native)
        if (
            compilation.mode != CompilationMode.VLLM_COMPILE
            or compilation.cudagraph_mode != CUDAGraphMode.FULL_AND_PIECEWISE
            or not compilation.is_attention_compiled_piecewise()
            or native.model_config.enforce_eager
        ):
            raise ValueError("Native config lost required compilation/graphs")
        reports.append(
            {
                "compilation_mode": int(compilation.mode),
                "cudagraph_mode": compilation.cudagraph_mode.name,
                "splitting_ops": compilation.splitting_ops,
                "attention_compiled_piecewise": compilation.is_attention_compiled_piecewise(),
                "logits_processors": [str(processor) for processor in engine_args.logits_processors],
                "logprobs_mode": engine_args.logprobs_mode,
                "tensor_parallel_size": native.parallel_config.tensor_parallel_size,
                "data_parallel_size": native.parallel_config.data_parallel_size,
                "expert_parallel": native.parallel_config.enable_expert_parallel,
                "dtype": str(native.model_config.dtype),
                "dispatcher_constructed": True,
            }
        )
        raise ConfigurationComplete

    kwargs = OmegaConf.to_container(cfg.generator.engine_init_kwargs, resolve=True)
    kwargs.pop("require_cuda_graph_capture")
    kwargs.pop("cuda_graph_capture_receipt_uri")
    kwargs.update(
        model=runai_model_uri(MODEL_URI),
        tokenizer=TOKENIZER,
        tokenizer_revision=TOKENIZER_REVISION,
        load_format="runai_streamer",
        enforce_eager=cfg.generator.enforce_eager,
        worker_extension_cls="skyrl_train.inference_engines.vllm.vllm_engine.WorkerWrap",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        enable_expert_parallel=True,
        distributed_executor_backend="uni",
        data_parallel_backend="mp",
        data_parallel_size=16,
        data_parallel_rank=0,
        data_parallel_address="127.0.0.1",
        data_parallel_rpc_port=29500,
        data_parallel_master_ports=list(range(29501, 29501 + VLLM_DATA_PARALLEL_MASTER_PORT_COUNT)),
        seed=cfg.trainer.seed,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        dtype="bfloat16",
        trust_remote_code=True,
        vllm_v1_disable_multiproc=True,
        weight_sync_pause_policy=resolve_weight_sync_pause_policy(cfg.generator),
        gpu_memory_utilization=cfg.generator.gpu_memory_utilization,
        num_gpus=1,
        noset_visible_devices=False,
        enable_sleep_mode=False,
        max_num_batched_tokens=cfg.generator.max_num_batched_tokens,
        max_num_seqs=cfg.generator.max_num_seqs,
        max_logprobs=33,
        enable_lora=False,
        max_lora_rank=64,
        max_loras=1,
        fully_sharded_loras=False,
        openai_sampling_params=OmegaConf.to_container(cfg.generator.sampling_params, resolve=True),
    )
    original = vllm_engine._create_async_engine
    try:
        # Use the real serving wrapper's AsyncEngineArgs construction. Stop only
        # after its real create_engine_config and dispatcher checks complete.
        vllm_engine._create_async_engine = inspect_config
        try:
            vllm_engine.AsyncVLLMInferenceEngine(**kwargs)
        except ConfigurationComplete:
            return reports[0]
        raise RuntimeError("Config probe unexpectedly created an inference engine")
    finally:
        vllm_engine._create_async_engine = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    _pin_boto3_s3_addressing_style()
    if torch.cuda.device_count() != 1 or os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "0":
        raise ValueError("Config preflight requires its registered1GB200 and runnerV1")
    table = ReadView(ARCHIVE).scan(MANIFEST_TABLE)
    manifest = ManifestRow.model_validate(table.to_pylist()[0])
    cfg = serving_config(args.output_prefix, manifest)
    old = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    old.generator.engine_init_kwargs.compilation_config.splitting_ops = [
        "vllm::unified_attention_with_output",
        "vllm::unified_kv_cache_update",
        "vllm::grug_moe_short_conv",
    ]
    try:
        native_config(old)
    except AssertionError as error:
        if "Compilation mode should be" not in str(error):
            raise
        old_failure = str(error)
    else:
        raise RuntimeError("Failed v4 splitting configuration did not reproduce")
    fixed = native_config(cfg)
    report = {
        "source": os.environ["GIT_COMMIT"],
        "passed": True,
        "vllm_version": vllm.__version__,
        "model": MODEL_URI,
        "old_dispatcher_assertion": old_failure,
        "fixed_config": fixed,
        "model_workers_started": 0,
        "model_weight_bytes_read": 0,
        "forward_passes": 0,
        "new_generations": 0,
        "optimizer_updates": 0,
        "device": torch.cuda.get_device_name(0),
    }
    io.write_bytes_atomic(args.output_prefix + "/receipt.json", json.dumps(report, indent=2).encode())
    print(json.dumps(report))


if __name__ == "__main__":
    main()
