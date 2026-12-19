# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the frozen AgentX pair on an H100, B200 or GB200 host."""

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from cohort_makespan import (
    MAX_CONTEXT,
    MODEL,
    MODEL_REVISION,
    Ingress,
    TracePriority,
    TraceRouting,
    Turn,
    freeze_turns,
    ordered_turns,
    replay,
    vllm_ingresses,
)
from gb200_rack import gb200_rack, rack_servers
from marin.external_dependencies import VLLM_GPU_RELEASE, VllmGpuRelease
from marin.inference.config import ServedModelConfig, VllmEngineConfig, VllmLauncherType, VllmSource
from marin.inference.serve import local_inference
from marin.inference.vllm_release import current_vllm_gpu_wheel, load_vllm_gpu_release
from rank_local_workers import native_servers
from rollout_panel import run_panel

HOST_SIZE = {"h100": 8, "b200": 8, "gb200": 4}


@contextmanager
def vllm_server(weights: Path, size: int, release: VllmGpuRelease, upstream_version: str | None, host: str):
    model = ServedModelConfig(
        weights=str(weights),
        api_model=MODEL,
        tokenizer=str(weights),
        tokenizer_revision=MODEL_REVISION,
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=MAX_CONTEXT,
    )
    engine = VllmEngineConfig(
        launcher=VllmLauncherType.CUDA,
        source=VllmSource.UPSTREAM if upstream_version else VllmSource.MARIN_FORK,
        version=upstream_version,
        release=None if upstream_version else release,
        max_num_batched_tokens=8192,
        max_num_seqs=16,
        extra_args=(
            "--enable-prefix-caching",
            "--gpu-memory-utilization",
            "0.9",
            "--data-parallel-size",
            str(size),
            "--enable-expert-parallel",
            "--all2all-backend",
            "allgather_reducescatter",
            "--attention-backend",
            "FLASH_ATTN",
        ),
    )
    with local_inference(model, engine, num_chips=size, host=host) as session:
        yield [session.model.endpoint.base_url.removesuffix("/v1")]
        session.check_alive()


async def warm_all_trays(ingresses: list[Ingress], warm: list[Turn], concurrency: int) -> None:
    """Preflight the longest prompt in every family on each tray."""
    async with asyncio.TaskGroup() as group:
        for slot in ingresses:
            group.create_task(replay([slot], MODEL, warm, concurrency, active_traces_per_replica=len(warm)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Local path to staged regional weights")
    parser.add_argument("--bundle", type=Path, required=True, help="The checksum-verified restored AgentX bundle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--copies", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--namespace", default="h100-makespan-1")
    parser.add_argument("--arms", choices=("native-first", "vllm-first", "native", "vllm"), default="native-first")
    parser.add_argument("--routing", type=TraceRouting, choices=list(TraceRouting), default=TraceRouting.HASH)
    parser.add_argument("--active-traces-per-replica", type=int)
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--vllm-active-traces", type=int, help="Maximum live traces on the single vLLM ingress")
    control.add_argument(
        "--matched-scheduling", action="store_true", help="Match both arms' logical admission windows and priority"
    )
    parser.add_argument("--nvlink-rack", action="store_true", help="Run on one Iris GB200 NVLink domain")
    parser.add_argument("--accelerator", choices=HOST_SIZE, default="h100")
    wheel = parser.add_mutually_exclusive_group()
    wheel.add_argument("--vllm-manifest", type=Path, help="Promoted Marin GPU release manifest")
    wheel.add_argument("--upstream-vllm-version", help="Exact upstream compiled control version")
    parser.add_argument(
        "--trace-priority", type=TracePriority, choices=list(TracePriority), default=TracePriority.FIFO
    )
    parser.add_argument("--trace-cost-hints", type=Path, help="JSON mapping task families to prior service seconds")
    parser.add_argument("--rank-local-retained-prompts", type=int, default=128)
    parser.add_argument("--rank-local-prefill-seqs", type=int, choices=(4, 8), default=8)
    parser.add_argument("--rank-local-kv-cache-contexts", type=int, choices=(16, 24), default=24)
    parser.add_argument("--gpus-per-native-replica", type=int, choices=(4, 8), default=4)
    parser.add_argument("--rollout-panel", type=Path)
    args = parser.parse_args()
    if args.copies < 1 or args.concurrency < 1:
        parser.error("--copies and --concurrency must be positive")
    if args.active_traces_per_replica is not None and args.active_traces_per_replica < 1:
        parser.error("--active-traces-per-replica must be positive")
    if args.vllm_active_traces is not None and args.vllm_active_traces < 1:
        parser.error("--vllm-active-traces must be positive")
    if args.trace_priority is TracePriority.CRITICAL_PATH and args.active_traces_per_replica is None:
        parser.error("--trace-priority critical-path requires --active-traces-per-replica")
    size = HOST_SIZE[args.accelerator]
    if size % args.gpus_per_native_replica:
        parser.error("The native replica must fit on this host")
    windows = size // args.gpus_per_native_replica
    if args.matched_scheduling and args.active_traces_per_replica is None:
        parser.error("--matched-scheduling requires --active-traces-per-replica")
    if args.matched_scheduling and args.arms not in ("native-first", "vllm-first"):
        parser.error("--matched-scheduling requires both arms")
    if args.trace_cost_hints is not None and (
        (args.active_traces_per_replica is None and args.vllm_active_traces is None)
        or args.trace_priority is not TracePriority.FIFO
    ):
        parser.error("--trace-cost-hints requires a bounded trace window and FIFO trace priority")
    if args.rank_local_retained_prompts < 1:
        parser.error("--rank-local-retained-prompts must be positive")
    if args.nvlink_rack and (
        args.accelerator != "gb200" or not args.matched_scheduling or args.routing is not TraceRouting.STRIPED
    ):
        parser.error("--nvlink-rack requires --accelerator gb200 --matched-scheduling --routing striped")
    rack = gb200_rack() if args.nvlink_rack else None
    if rack and (args.copies < rack.job.num_tasks or args.copies % rack.job.num_tasks):
        parser.error("Use an equal number of complete AgentX copies per GB200 tray")
    host = rack.job.advertise_host if rack else "127.0.0.1"
    release = load_vllm_gpu_release(args.vllm_manifest) or VLLM_GPU_RELEASE
    if args.arms != "native" and not args.upstream_vllm_version:
        wheel = current_vllm_gpu_wheel(release)
        target = "9.0" if args.accelerator == "h100" else "10.0"
        if target not in wheel.sm_targets:
            parser.error(f"{release.release_tag} lacks {wheel.architecture} SM{target}. Choose a compatible control.")
    vllm_pin = f"upstream-{args.upstream_vllm_version}" if args.upstream_vllm_version else release.release_tag
    if not args.weights.is_absolute() or not (args.weights / "config.json").is_file():
        parser.error("--weights must point to a staged local checkpoint")
    pinned_metadata = {
        "config.json": "c7e1e7ac08e7b8b712d2728596765d2a5f954a7372ba1090cf87709e5fa9fbd5",
        "model.safetensors.index.json": "7737eed0ad5faa748e709ae9fb7dfb1baded1e5a18b2d811cf13f69776b4869d",
    }
    for name, expected_digest in pinned_metadata.items():
        if hashlib.sha256((args.weights / name).read_bytes()).hexdigest() != expected_digest:
            raise ValueError(f"Regional checkpoint has unexpected {name} for {MODEL_REVISION}")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(size)))).split(",")
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).splitlines()
    if (
        len(devices) != size
        or len(gpu_info) != size
        or any(args.accelerator.upper() not in gpu.split(",")[0].split() for gpu in gpu_info)
    ):
        raise RuntimeError(f"Expected one host with {size} {args.accelerator} GPUs, got {gpu_info}")

    args.output.mkdir(parents=True, exist_ok=False)
    turns, cohort = freeze_turns(args.bundle, args.copies, args.namespace)
    cost_ordered_turns, cost_hint_sha256 = ordered_turns(turns, args.trace_cost_hints)
    warm_turns, _ = freeze_turns(args.bundle, 1, args.namespace + "-warmup")
    longest = {}
    for turn in warm_turns:
        if turn.root not in longest or len(longest[turn.root].prompt) < len(turn.prompt):
            longest[turn.root] = turn
    warm = [replace(turn, predecessors=(), output_tokens=2) for turn in longest.values()]
    cohort.update(
        concurrency=args.concurrency,
        namespace=args.namespace,
        model=MODEL,
        trays=rack.job.num_tasks if rack else 1,
        nvlink_fabric=rack.fabric if rack else None,
        devices=gpu_info,
        model_revision=MODEL_REVISION,
        accelerator=args.accelerator,
        matched_scheduling=args.matched_scheduling,
    )
    (args.output / "cohort.json").write_text(json.dumps(cohort, indent=2) + "\n")
    print(f"AGENTX_COHORT_PREPARED {cohort['cohort_sha256']} {len(turns)} turns", flush=True)
    arms = {
        "native-first": ("native", "vllm"),
        "vllm-first": ("vllm", "native"),
        "native": ("native",),
        "vllm": ("vllm",),
    }[args.arms]
    summaries = {}
    for arm in arms:
        out = args.output / arm
        out.mkdir()
        server = (
            native_servers(
                args.weights,
                out,
                devices,
                accelerator=args.accelerator,
                host=host,
                width=args.gpus_per_native_replica,
                retained_prompts=args.rank_local_retained_prompts,
                max_seqs_in_prefill=args.rank_local_prefill_seqs,
                kv_cache_contexts=args.rank_local_kv_cache_contexts,
                rollout=args.rollout_panel is not None,
            )
            if arm == "native"
            else vllm_server(args.weights, size, release, args.upstream_vllm_version, host)
        )
        boot_started = time.monotonic()
        with rack_servers(rack, arm, server) if rack else server as urls:
            if not urls:
                continue
            if args.rollout_panel:
                asyncio.run(run_panel(args.rollout_panel, urls, arm, size, vllm_pin, out))
                continue
            boot_seconds = time.monotonic() - boot_started
            warm_started = time.monotonic()
            ingresses = [Ingress(url) for url in urls]
            if arm == "vllm" and args.matched_scheduling:
                ingresses = vllm_ingresses(urls, size, windows * len(urls))
            if rack:
                asyncio.run(warm_all_trays(ingresses, warm, args.concurrency))
            else:
                asyncio.run(replay(ingresses, MODEL, warm, args.concurrency))
            warm_seconds = time.monotonic() - warm_started
            print(f"AGENTX_COHORT_RELEASE {arm} {cohort['cohort_sha256']}", flush=True)
            shared = arm == "native" or args.matched_scheduling
            routing = args.routing if shared else TraceRouting.HASH
            worker_logs = sorted(out.glob("replica-*/worker.log"))
            worker_log_offsets = {str(path.relative_to(out)): path.stat().st_size for path in worker_logs}
            active_traces = args.active_traces_per_replica if shared else args.vllm_active_traces
            use_cost_hints = cost_hint_sha256 is not None and active_traces is not None
            priority = args.trace_priority if shared else TracePriority.FIFO
            result = asyncio.run(
                replay(
                    ingresses,
                    MODEL,
                    cost_ordered_turns if use_cost_hints else turns,
                    args.concurrency,
                    progress=True,
                    routing=routing,
                    active_traces_per_replica=active_traces,
                    trace_priority=priority,
                )
            )
        result = cohort | result
        result.update(
            endpoints=urls,
            endpoint_count=len(urls),
            vllm_dp_size=size if arm == "vllm" else None,
            server_ready_seconds=boot_seconds,
            warmup_seconds=warm_seconds,
            backend=arm,
            routing=routing.value,
            active_traces_per_replica=active_traces,
            trace_priority="historical-cost" if use_cost_hints else priority.value,
            trace_cost_hints_sha256=cost_hint_sha256 if use_cost_hints else None,
            native_engine="rank-local" if arm == "native" else None,
            gpus_per_native_replica=args.gpus_per_native_replica if arm == "native" else None,
            rank_local_retained_prompts=args.rank_local_retained_prompts if arm == "native" else None,
            rank_local_prefill_seqs=args.rank_local_prefill_seqs if arm == "native" else None,
            rank_local_kv_cache_contexts=args.rank_local_kv_cache_contexts if arm == "native" else None,
            worker_log_offsets=worker_log_offsets,
            vllm_release=vllm_pin if arm == "vllm" else None,
        )
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        summaries[arm] = {key: val for key, val in result.items() if key != "requests"}
        print("AGENTX_COHORT_ARM " + json.dumps(summaries[arm], sort_keys=True), flush=True)

    if len(summaries) < 2:
        return
    if args.matched_scheduling and summaries["native"]["admissions"] != summaries["vllm"]["admissions"]:
        raise RuntimeError("Admission order differed between the matched arms")
    result = {
        "arms": summaries,
        "native_over_vllm_makespan": summaries["native"]["makespan_seconds"] / summaries["vllm"]["makespan_seconds"],
    }
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print("AGENTX_COHORT_COMPARISON " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
