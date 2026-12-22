# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Phase 2 serving specs and an Iris launcher for the three models.

GLM and Inkling stream or stage from S3; DeepSeek needs local staging because
its 98 GB engram tensor defeats object-store streaming. The launcher submits a
brokered root with one CPU task; the service starts the requested number of
TP8 replicas on `cw-rno2a`.
"""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

from fray.iris_backend import convert_constraints, convert_environment, convert_resources
from fray.types import ResourceConfig, create_environment
from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.cluster.types import Entrypoint
from iris.rpc.proto_display import priority_band_value
from marin.inference.config import (
    BrokerConfig,
    InferenceProxyConfig,
    InferenceWorkerConfig,
    IrisConfig,
    ObjectStoreLoadMode,
    ServedModelConfig,
    ServingGeometry,
    UpstreamVllmNightly,
    VllmEngineConfig,
    VllmLauncherType,
    VllmSource,
)
from marin.inference.iris import IrisServiceConfig, run_iris_service
from rigging.timing import Duration

WORKSPACE = __file__.rsplit("/experiments/", 1)[0]
CLUSTER = "cw-rno2a"
GLM_PREFIX = "s3://marin-rno2a/marin/users/benfeuer/models/glm-5.3-flash/46a050bec13002ad29ee795c16e61cf4fa3c4a9c"
DEEPSEEK_REV = "1589ebaad349c28fa53ee02584ff0b48c1728522"
DEEPSEEK_PREFIX = f"s3://marin-rno2a/marin/users/benfeuer/models/deepseek-v4.1-flash-1214/{DEEPSEEK_REV}"
INKLING_REV = "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
INKLING_PREFIX = f"s3://marin-rno2a/marin/users/benfeuer/models/inkling-2-small/{INKLING_REV}"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    api_model: str
    weights: str
    tokenizer: str
    tokenizer_revision: str
    served_by: str
    max_model_len: int
    max_num_batched_tokens: int
    max_num_seqs: int
    host_memory: str
    disk: str
    load_mode: ObjectStoreLoadMode
    engine: VllmEngineConfig
    reasoning: str


def glm_spec() -> ModelSpec:
    return ModelSpec(
        name="glm-5.3-flash",
        api_model="glm-5.3",
        weights=GLM_PREFIX,
        tokenizer="zai-org/GLM-5.3-Flash",
        tokenizer_revision="46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
        served_by="upstream-vllm-0.34.0",
        max_model_len=262144,
        max_num_batched_tokens=4096,
        max_num_seqs=256,
        host_memory="512g",
        disk="200g",
        load_mode=ObjectStoreLoadMode.STREAM,
        engine=VllmEngineConfig(
            launcher=VllmLauncherType.CUDA,
            source=VllmSource.UPSTREAM,
            version="0.34.0",
            max_num_batched_tokens=4096,
            max_num_seqs=256,
            startup_timeout_seconds=3600,
            extra_args=(
                "--gpu-memory-utilization",
                "0.90",
                "--kv-cache-dtype",
                "auto",
                "--disable-flashinfer-autotune",
                "--enable-prefix-caching",
                "--tool-call-parser",
                "glm47",
                "--reasoning-parser",
                "glm47",
                "--enable-auto-tool-choice",
                "--limit-mm-per-prompt",
                '{"image":0,"video":0}',
            ),
        ),
        reasoning="max",
    )


def deepseek_spec() -> ModelSpec:
    return ModelSpec(
        name="deepseek-v4.1-flash-1214",
        api_model="deepseek-v4.1-flash-1214",
        weights=DEEPSEEK_PREFIX,
        tokenizer="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        tokenizer_revision=DEEPSEEK_REV,
        served_by="marin-fork",
        max_model_len=262144,
        max_num_batched_tokens=4096,
        max_num_seqs=None,
        host_memory="1600g",
        disk="700g",
        load_mode=ObjectStoreLoadMode.STAGE_LOCAL,
        engine=VllmEngineConfig(
            launcher=VllmLauncherType.CUDA,
            source=VllmSource.MARIN_FORK,
            max_num_batched_tokens=4096,
            max_num_seqs=None,
            startup_timeout_seconds=3600,
            extra_args=(
                "--enable-prefix-caching",
                "--tokenizer-mode",
                "deepseek_v41",
                "--engram-config",
                '{"cpu_offload":true}',
                "--default-chat-template-kwargs",
                '{"reasoning_effort":"max"}',
                "--tool-call-parser",
                "deepseek_v41",
                "--reasoning-parser",
                "deepseek_v41",
                "--enable-auto-tool-choice",
                "--limit-mm-per-prompt",
                '{"image":0,"video":0}',
            ),
        ),
        reasoning="max",
    )


def inkling_spec(raw_tools: bool = False, plugin_tools: bool = False, linear_reasoning: bool = False) -> ModelSpec:
    # The server-side Inkling tool parser re-scans the whole completion per chunk
    # on the event-loop thread and freezes the API server (STATUS.md, 2026-12-21
    # freeze captures). Without --enable-auto-tool-choice vLLM returns the raw
    # block text, which the rollout client parses once per final completion.
    if raw_tools:
        tool_args: tuple[str, ...] = ()
    elif plugin_tools and linear_reasoning:
        tool_args = (
            "--tool-call-parser",
            "inkling_raw",
            "--tool-parser-plugin",
            "/app/experiments/openenv_bringup/pyplugins/inkling_raw_plugin.py",
            "--reasoning-parser",
            "inkling_linear",
            "--reasoning-parser-plugin",
            "/app/experiments/openenv_bringup/pyplugins/inkling_linear_reasoning_plugin.py",
            "--enable-auto-tool-choice",
        )
    elif plugin_tools:
        # The reasoning parser reaches the same per-chunk Inkling scan through
        # ParserEngineReasoningAdapter.count_reasoning_tokens, so plugin mode
        # drops it too; thinking blocks stay in the raw text and the tool
        # parser strips them.
        tool_args = (
            "--tool-call-parser",
            "inkling_raw",
            "--tool-parser-plugin",
            "/app/experiments/openenv_bringup/pyplugins/inkling_raw_plugin.py",
            "--enable-auto-tool-choice",
        )
    else:
        tool_args = ("--tool-call-parser", "inkling", "--reasoning-parser", "inkling", "--enable-auto-tool-choice")
    return ModelSpec(
        name="inkling-2-small-h100",
        api_model="inkling-2-small",
        weights=INKLING_PREFIX,
        tokenizer="thinkingmachines/Inkling-2-Small",
        tokenizer_revision=INKLING_REV,
        served_by="upstream-vllm-nightly-0.34.1rc1.dev13",
        max_model_len=131072,
        max_num_batched_tokens=4096,
        max_num_seqs=16,
        host_memory="1024g",
        disk="600g",
        load_mode=ObjectStoreLoadMode.STAGE_LOCAL,
        engine=VllmEngineConfig(
            launcher=VllmLauncherType.CUDA,
            source=VllmSource.UPSTREAM,
            version="0.34.1rc1.dev13+g12eb1d4ee",
            nightly=UpstreamVllmNightly(
                commit="12eb1d4eec9288b21f5d6d0ac31ffe84f47d91da",
                torch_backend="cu132",
                cuda_toolchain_version="13.2.78",
            ),
            max_num_batched_tokens=4096,
            max_num_seqs=16,
            startup_timeout_seconds=3600,
            extra_args=(
                "--default-chat-template-kwargs",
                '{"reasoning_effort":"xhigh"}',
                *tool_args,
                "--limit-mm-per-prompt",
                '{"image":0}',
            ),
        ),
        reasoning="xhigh",
    )


SPECS = {"glm": glm_spec, "deepseek": deepseek_spec, "inkling": inkling_spec}


def _service(spec: ModelSpec, instances: int, endpoint: str, host_memory: str | None) -> IrisServiceConfig:
    worker_resources = ResourceConfig.with_gpu(
        "H100",
        count=8,
        cpu=32,
        ram=host_memory or spec.host_memory,
        disk=spec.disk,
        preemptible=False,
    )
    geometry = ServingGeometry(
        tensor_parallel_size=8,
        data_parallel_size=1,
        pipeline_parallel_size=1,
        gpus_per_task=8,
    )
    return IrisServiceConfig(
        model=ServedModelConfig(
            weights=spec.weights,
            api_model=spec.api_model,
            tokenizer=spec.tokenizer,
            tokenizer_revision=spec.tokenizer_revision,
            max_model_len=spec.max_model_len,
            tensor_parallel_size=8,
            object_store_load_mode=spec.load_mode,
        ),
        engine=spec.engine,
        iris=IrisConfig(
            worker_resources=worker_resources,
            worker_environment=create_environment(workspace=WORKSPACE, env_vars={"MARIN_PREFIX": "s3://marin-rno2a/marin"}),
            serving_geometry=geometry,
            cache_ttl_days=0,
            endpoint_ready_timeout_seconds=3600,
            endpoint_health_timeout_seconds=3600,
            priority=priority_band_value("interactive"),
            max_retries_preemption=10,
        ),
        endpoint_name=endpoint,
        instances=instances,
        broker=BrokerConfig(
            worker=InferenceWorkerConfig(max_in_flight=16, request_timeout_seconds=9000),
            request_lease_timeout_seconds=9500,
            proxy=InferenceProxyConfig(request_timeout_seconds=10000),
        ),
        timeout_hours=None,
        controller_proxy_timeout_seconds=10800,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(SPECS))
    parser.add_argument("--instances", type=int, default=14)
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--host-memory", default=None)
    parser.add_argument("--broker", action="store_true", help="Force a broker even for one instance")
    parser.add_argument("--raw-tools", action="store_true", help="Serve Inkling without server-side tool/reasoning parsing")
    parser.add_argument("--plugin-tools", action="store_true", help="Serve Inkling with the once-per-completion tool parser plugin")
    parser.add_argument("--linear-reasoning", action="store_true", help="Pair the tool plugin with the linear reasoning parser plugin")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.model == "inkling" and (args.raw_tools or args.plugin_tools or args.linear_reasoning):
        spec = inkling_spec(
            raw_tools=args.raw_tools, plugin_tools=args.plugin_tools, linear_reasoning=args.linear_reasoning
        )
    else:
        spec = SPECS[args.model]()
    endpoint = args.endpoint or f"/serve/{spec.name}-phase2"
    name = args.name or f"{spec.name}-phase2"
    service = _service(spec, args.instances, endpoint, args.host_memory)
    summary = {
        "model": spec.name,
        "api_model": spec.api_model,
        "weights": spec.weights,
        "served_by": spec.served_by,
        "load_mode": spec.load_mode.value,
        "reasoning": spec.reasoning,
        "instances": args.instances,
        "gpus": args.instances * 8,
        "endpoint": endpoint,
        "host_memory": spec.host_memory,
        "disk": spec.disk,
    }
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return
    with connect_controller(cluster_name="marin") as info:
        with IrisClient.remote(info.url, workspace=Path(WORKSPACE), credentials=info.credentials) as client:
            root = ResourceConfig.with_cpu(
                cpu=2,
                ram="8g",
                disk="20g",
                preemptible=False,
                target_cluster=CLUSTER,
            )
            job = client.submit(
                name=name,
                entrypoint=Entrypoint.from_callable(run_iris_service, service),
                resources=convert_resources(root),
                constraints=convert_constraints(root),
                environment=convert_environment(create_environment(workspace=WORKSPACE)),
                ports=["http"],
                priority_band=priority_band_value("interactive"),
                max_retries_failure=1,
                max_retries_preemption=10,
                timeout=Duration.from_hours(72),
            )
            summary["job"] = str(job.job_id)
            print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
