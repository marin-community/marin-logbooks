# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate Big Mochi RL step 200 on the frozen fresh service desks from a CPU coordinator."""

import argparse
import json
import logging
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from fray.types import ResourceConfig, create_environment
from iris.rpc.proto_display import priority_band_value
from marin.inference.config import (
    IrisConfig,
    RemoteInferenceConfig,
    ServedModelConfig,
    ServingGeometry,
    VllmEngineConfig,
    VllmLauncherType,
    VllmSource,
)
from marin.inference.iris import remote_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import SecretBehavior
from rigging.timing import Duration

from experiments.post_training.festival.browser import desk_catalog, fresh_digest

from .desk_eval import CONTEXT, MOCHI, MOCHI_INDEX, run_panel

CONFIG_HASH = "1a05f3dbaddd2c1aa28064dc0d4140d53d80cf5c25a7c8418b0e013c91b1a43e"
TEMPLATE_HASH = "6f55d2ce5974bbcc5d1636c564cddddc945465edecc56e3a391486268af4d930"
GEOMETRY = ServingGeometry(tensor_parallel_size=1, data_parallel_size=16, pipeline_parallel_size=1, gpus_per_task=4)
# The ShortConv split preserves piecewise prefill and full decode graphs on the Marin wheel.
COMPILATION = {
    "cudagraph_mode": "FULL_AND_PIECEWISE",
    "splitting_ops": [
        "vllm::unified_attention_with_output",
        "vllm::unified_kv_cache_update",
        "vllm::grug_moe_short_conv",
    ],
    "inductor_compile_config": {
        "enable_auto_functionalized_v2": False,
        "combo_kernels": True,
        "benchmark_combo_kernel": True,
    },
}


def inference(weights: StoragePath) -> RemoteInferenceConfig:
    """Stream the original BF16 export into one distributed GB200 server."""
    return RemoteInferenceConfig(
        model=ServedModelConfig(weights=str(weights), api_model="mochi", tensor_parallel_size=1, max_model_len=CONTEXT),
        engine=VllmEngineConfig(
            launcher=VllmLauncherType.CUDA,
            source=VllmSource.MARIN_FORK,
            max_num_seqs=64,
            max_num_batched_tokens=2048,
            extra_args=(
                "--enable-expert-parallel",
                "--reasoning-parser",
                "grug",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "hermes",
                "--generation-config",
                "vllm",
                "--gpu-memory-utilization",
                "0.9",
                "--model-loader-extra-config",
                json.dumps(dict(distributed=True, concurrency=4, memory_limit=16 * 1024**3)),
                "--compilation-config",
                json.dumps(COMPILATION),
            ),
        ),
        iris=IrisConfig(
            worker_resources=ResourceConfig.with_gpu(
                "GB200", count=GEOMETRY.gpus_per_task, replicas=GEOMETRY.task_count, cpu=100, ram="880g", disk="1t"
            ),
            serving_geometry=GEOMETRY,
            worker_environment=create_environment(
                env_vars={"VLLM_USE_NCCL_SYMM_MEM": "1"}, secret_behavior=SecretBehavior.ISOLATE
            ),
            priority=priority_band_value("batch"),
            max_retries_failure=0,
            task_timeout=Duration.from_hours(4),
            endpoint_ready_timeout_seconds=10800,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=StoragePath, required=True)
    parser.add_argument("--archive", type=StoragePath, required=True)
    parser.add_argument("--output", type=StoragePath, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    if args.output.exists():
        raise FileExistsError(args.output)
    for name, digest in [
        ("config.json", CONFIG_HASH),
        ("chat_template.jinja", TEMPLATE_HASH),
        ("model.safetensors.index.json", MOCHI_INDEX),
    ]:
        if sha256((args.weights / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected model artifact {name}")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "tasks.parquet"
        path.write_bytes(args.archive.read_bytes())
        digest = fresh_digest(path)
        tasks = list(desk_catalog(path, digest).values())
    with remote_inference(inference(args.weights)) as session:
        run_panel(tasks, session.model.endpoint, digest, args.output, MOCHI, MOCHI_INDEX)


if __name__ == "__main__":
    main()
