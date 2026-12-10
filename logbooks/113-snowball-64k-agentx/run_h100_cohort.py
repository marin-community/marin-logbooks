# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run exact fixed-cohort AgentX on one eight-H100 host."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path

from cohort_makespan import MAX_CONTEXT, MODEL, MODEL_REVISION, TracePriority, TraceRouting, freeze_turns, replay
from marin.external_dependencies import VLLM_GPU_RELEASE
from marin.inference.config import ServedModelConfig, VllmEngineConfig, VllmLauncherType, VllmSource
from marin.inference.serve import local_inference
from rank_local_workers import native_servers as rank_local_servers

from experiments.evaluation.knotmeter.replicated_h100_probe import REPLICA_OPTIONS, wait_ready

H100_COUNT = 8
GPUS_PER_REPLICA = 4


@contextmanager
def native_servers(weights: Path, output: Path, concurrency: int, devices: list[str], *, gpus_per_replica: int):
    folders = [output / f"replica-{rank}" for rank in range(H100_COUNT // gpus_per_replica)]
    worker_opts = REPLICA_OPTIONS.split()
    cache_contexts = worker_opts.index("--kv-cache-contexts") + 1
    worker_opts[cache_contexts] = str(int(worker_opts[cache_contexts]) * gpus_per_replica // GPUS_PER_REPLICA)
    packed_tokens = ((concurrency + gpus_per_replica - 1) // gpus_per_replica) * gpus_per_replica
    tokens = min(8 * gpus_per_replica, packed_tokens)
    buckets = [str(size) for size in (4, 8, 16, 32) if size < tokens and size % gpus_per_replica == 0]
    workers = []
    try:
        for rank, folder in enumerate(folders):
            folder.mkdir()
            start = rank * gpus_per_replica
            environment = os.environ | {
                "CUDA_VISIBLE_DEVICES": ",".join(devices[start : start + gpus_per_replica]),
                "IRIS_OUTPUT_DIR": str(folder),
                "JAX_PLATFORMS": "cuda,cpu",
                "XLA_PYTHON_CLIENT_MEM_FRACTION": ".95",
            }
            command = [
                sys.executable,
                "-m",
                "experiments.evaluation.knotmeter.native_snowball_probe",
                "--accelerator",
                f"h100x{gpus_per_replica}",
                "--weights",
                str(weights),
                "--ready-file",
                str(folder / "ready"),
                "--concurrency",
                str(concurrency),
                "--max-rounds",
                "16",
                "--max-tokens-per-round",
                str(tokens),
                *worker_opts,
            ]
            if gpus_per_replica == H100_COUNT:
                command.append("--layerwise-load")
            if buckets:
                command.extend(("--decode-buckets", *buckets))
            workers.append(subprocess.Popen(command, env=environment, stderr=subprocess.STDOUT))
        yield wait_ready(workers, folders)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            try:
                worker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


@contextmanager
def vllm_server(weights: Path):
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
        source=VllmSource.MARIN_FORK,
        max_num_batched_tokens=8192,
        max_num_seqs=16,
        extra_args=(
            "--enable-prefix-caching",
            "--gpu-memory-utilization",
            "0.9",
            "--data-parallel-size",
            str(H100_COUNT),
            "--enable-expert-parallel",
            "--all2all-backend",
            "allgather_reducescatter",
            "--attention-backend",
            "FLASH_ATTN",
        ),
    )
    with local_inference(model, engine, num_chips=H100_COUNT) as session:
        yield [session.model.endpoint.base_url.removesuffix("/v1")]
        session.check_alive()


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
    parser.add_argument("--vllm-active-traces", type=int, help="Maximum live traces on the vLLM ingress")
    parser.add_argument("--trace-priority", type=TracePriority, choices=list(TracePriority), default=TracePriority.FIFO)
    parser.add_argument("--trace-cost-hints", type=Path, help="JSON mapping task families to prior service seconds")
    parser.add_argument("--native-engine", choices=("historical", "rank-local"), default="historical")
    parser.add_argument("--rank-local-retained-prompts", type=int)
    parser.add_argument("--rank-local-prefill-seqs", type=int, choices=(4, 8))
    parser.add_argument("--rank-local-kv-cache-contexts", type=int, choices=(16, 24))
    parser.add_argument("--gpus-per-native-replica", type=int, choices=(4, 8), default=GPUS_PER_REPLICA)
    args = parser.parse_args()
    if args.copies < 1 or args.concurrency < 1:
        parser.error("--copies and --concurrency must be positive")
    if args.active_traces_per_replica is not None and args.active_traces_per_replica < 1:
        parser.error("--active-traces-per-replica must be positive")
    if args.vllm_active_traces is not None and args.vllm_active_traces < 1:
        parser.error("--vllm-active-traces must be positive")
    if args.trace_priority is TracePriority.CRITICAL_PATH and args.active_traces_per_replica is None:
        parser.error("--trace-priority critical-path requires --active-traces-per-replica")
    if args.native_engine == "rank-local" and args.gpus_per_native_replica != GPUS_PER_REPLICA:
        parser.error("The qualified rank-local worker uses four GPUs per replica")
    if args.trace_cost_hints is not None and (
        (args.active_traces_per_replica is None and args.vllm_active_traces is None)
        or args.trace_priority is not TracePriority.FIFO
    ):
        parser.error("--trace-cost-hints requires a bounded trace window and FIFO trace priority")
    if args.rank_local_retained_prompts is not None and (
        args.native_engine != "rank-local" or args.rank_local_retained_prompts < 1
    ):
        parser.error("--rank-local-retained-prompts requires the rank-local engine and a positive count")
    if args.rank_local_prefill_seqs is not None and args.native_engine != "rank-local":
        parser.error("--rank-local-prefill-seqs requires the rank-local engine")
    if args.rank_local_kv_cache_contexts is not None and args.native_engine != "rank-local":
        parser.error("--rank-local-kv-cache-contexts requires the rank-local engine")
    if not args.weights.is_absolute() or not (args.weights / "config.json").is_file():
        parser.error("--weights must point to a staged local checkpoint")
    pinned_metadata = {
        "config.json": "c7e1e7ac08e7b8b712d2728596765d2a5f954a7372ba1090cf87709e5fa9fbd5",
        "model.safetensors.index.json": "7737eed0ad5faa748e709ae9fb7dfb1baded1e5a18b2d811cf13f69776b4869d",
    }
    for name, expected_digest in pinned_metadata.items():
        if hashlib.sha256((args.weights / name).read_bytes()).hexdigest() != expected_digest:
            raise ValueError(f"Regional checkpoint has unexpected {name} for {MODEL_REVISION}")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).splitlines()
    if len(devices) != H100_COUNT or len(gpu_info) != H100_COUNT or any("H100" not in gpu for gpu in gpu_info):
        raise RuntimeError("Expected one host with exactly eight admitted H100 GPUs")

    args.output.mkdir(parents=True, exist_ok=False)
    turns, cohort = freeze_turns(args.bundle, args.copies, args.namespace)
    cost_ordered_turns = turns
    cost_hint_sha256 = None
    if args.trace_cost_hints is not None:
        hint_bytes = args.trace_cost_hints.read_bytes()
        hints = json.loads(hint_bytes)
        families = {turn.root.split("/", 1)[1] for turn in turns}
        if not isinstance(hints, dict) or any(
            type(hints.get(family)) not in (int, float) or not math.isfinite(hints[family]) or hints[family] <= 0
            for family in families
        ):
            parser.error("--trace-cost-hints requires a positive finite cost for every task family")
        cost_ordered_turns = sorted(turns, key=lambda turn: hints[turn.root.split("/", 1)[1]], reverse=True)
        cost_hint_sha256 = hashlib.sha256(hint_bytes).hexdigest()
    warm_turns, _ = freeze_turns(args.bundle, 1, args.namespace + "-warmup")
    longest = {}
    for turn in warm_turns:
        if turn.root not in longest or len(longest[turn.root].prompt) < len(turn.prompt):
            longest[turn.root] = turn
    warm = [replace(turn, predecessors=(), output_tokens=2) for turn in longest.values()]
    cohort.update(
        concurrency=args.concurrency, namespace=args.namespace, devices=gpu_info, model_revision=MODEL_REVISION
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
    serve_native = (
        partial(
            rank_local_servers,
            retained_prompts=args.rank_local_retained_prompts,
            max_seqs_in_prefill=args.rank_local_prefill_seqs or 4,
            kv_cache_contexts=args.rank_local_kv_cache_contexts or 16,
        )
        if args.native_engine == "rank-local"
        else partial(native_servers, gpus_per_replica=args.gpus_per_native_replica)
    )

    for arm in arms:
        out = args.output / arm
        out.mkdir()
        server = (
            serve_native(args.weights, out, args.concurrency, devices) if arm == "native" else vllm_server(args.weights)
        )
        boot_started = time.monotonic()
        with server as urls:
            boot_seconds = time.monotonic() - boot_started
            warm_started = time.monotonic()
            asyncio.run(replay(urls, MODEL, warm, args.concurrency))
            warm_seconds = time.monotonic() - warm_started
            print(f"AGENTX_COHORT_RELEASE {arm} {cohort['cohort_sha256']}", flush=True)
            routing = args.routing if arm == "native" else TraceRouting.HASH
            worker_logs = sorted(out.glob("replica-*/worker.log"))
            worker_log_offsets = {str(path.relative_to(out)): path.stat().st_size for path in worker_logs}
            active_traces = args.active_traces_per_replica if arm == "native" else args.vllm_active_traces
            use_cost_hints = cost_hint_sha256 is not None and active_traces is not None
            priority = args.trace_priority if arm == "native" else TracePriority.FIFO
            result = asyncio.run(
                replay(
                    urls,
                    MODEL,
                    cost_ordered_turns if use_cost_hints else turns,
                    args.concurrency,
                    progress=True,
                    routing=routing,
                    active_traces_per_replica=active_traces,
                    trace_priority=priority,
                )
            )
        result.update(
            cohort_sha256=cohort["cohort_sha256"],
            server_ready_seconds=boot_seconds,
            warmup_seconds=warm_seconds,
            backend=arm,
            routing=routing.value,
            active_traces_per_replica=active_traces,
            trace_priority="historical-cost" if use_cost_hints else priority.value,
            trace_cost_hints_sha256=cost_hint_sha256 if use_cost_hints else None,
            native_engine=args.native_engine if arm == "native" else None,
            gpus_per_native_replica=args.gpus_per_native_replica if arm == "native" else None,
            rank_local_retained_prompts=args.rank_local_retained_prompts if arm == "native" else None,
            rank_local_prefill_seqs=(
                (args.rank_local_prefill_seqs or 4) if arm == "native" and args.native_engine == "rank-local" else None
            ),
            rank_local_kv_cache_contexts=(
                (args.rank_local_kv_cache_contexts or 16)
                if arm == "native" and args.native_engine == "rank-local"
                else None
            ),
            worker_log_offsets=worker_log_offsets,
            vllm_release=VLLM_GPU_RELEASE.release_tag if arm == "vllm" else None,
        )
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        summaries[arm] = {key: val for key, val in result.items() if key != "requests"}
        print("AGENTX_COHORT_ARM " + json.dumps(summaries[arm], sort_keys=True), flush=True)

    if len(summaries) < 2:
        return
    result = {
        "arms": summaries,
        "native_over_vllm_makespan": summaries["native"]["makespan_seconds"] / summaries["vllm"]["makespan_seconds"],
    }
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print("AGENTX_COHORT_COMPARISON " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
