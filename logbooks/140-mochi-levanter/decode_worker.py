# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One bounded EP8 or EP16 vLLM server and archived-length replay. The HTTP listener is loopback only."""

import asyncio
import contextlib
import hashlib
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import aiohttp
from marin.inference.config import ServingGeometry
from marin.inference.iris_vllm import (
    iris_vllm_followers,
    iris_vllm_launch,
    notify_iris_vllm_stopped,
    wait_for_iris_vllm_shutdown,
)
from rigging.filesystem.storage_path import StoragePath

from .decode_plan import ARMS

HERE = Path(__file__).resolve().parent
ENDPOINT = "http://127.0.0.1:8011"


def command(arm, launch, model, draft):
    compilation = dict(
        cudagraph_mode="FULL_AND_PIECEWISE",
        splitting_ops=[
            "vllm::unified_attention_with_output",
            "vllm::unified_kv_cache_update",
            "vllm::grug_moe_short_conv",
        ],
        inductor_compile_config=dict(
            enable_auto_functionalized_v2=False, combo_kernels=True, benchmark_combo_kernel=True
        ),
    )
    args = [
        "bash",
        str(HERE / "serve_decode.sh"),
        arm[2],
        model,
        "--served-model-name",
        "mochi",
        "--host",
        "127.0.0.1",
        "--port",
        "8011",
        "--tokenizer",
        "marin-community/marin-tokenizer-tools",
        "--tokenizer-revision",
        "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09",
        "--load-format",
        "runai_streamer",
        "--model-loader-extra-config",
        json.dumps(dict(distributed=True, concurrency=4, memory_limit=17179869184)),
        "--max-model-len",
        "262144",
        "--max-num-seqs",
        "128",
        "--max-num-batched-tokens",
        "2048",
        "--gpu-memory-utilization",
        "0.97" if arm == "tp1ep8" else "0.90",
        "--dtype",
        "bfloat16",
        "--enable-expert-parallel",
        "--no-enable-prefix-caching",
        "--moe-backend",
        ARMS[arm].backend,
        "--attention-backend",
        "FLASHINFER",
        "--compilation-config",
        json.dumps(compilation),
        "--generation-config",
        "vllm",
        *launch.extra_cli_args,
    ]
    if ARMS[arm].proposals:
        spec = dict(
            method="dspark",
            model=draft,
            num_speculative_tokens=ARMS[arm].proposals,
            draft_load_config=dict(load_format="runai_streamer"),
            draft_sample_method="probabilistic",
            rejection_sample_method="standard",
        )
        args.extend(["--speculative-config", json.dumps(spec)])
    return args


def save(output, name, obj):
    dst = StoragePath(output + "/" + name + ".json")
    if dst.exists():
        raise FileExistsError(name)
    dst.write_bytes(json.dumps(obj, allow_nan=False).encode())


async def counters(client):
    async with client.get(ENDPOINT + "/metrics") as response:
        response.raise_for_status()
        text = await response.text()
    return parse_counters(text)


def parse_counters(text):
    result = Counter()
    for line in text.splitlines():
        name = line.split("{")[0]
        if name in (
            "vllm:spec_decode_num_drafts_total",
            "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total",
            "vllm:generation_tokens_total",
            "vllm:num_preemptions_total",
        ):
            result[name] += float(line.split()[-1])
        if name == "vllm:spec_decode_num_accepted_tokens_per_pos_total":
            position = int(re.search(r'position="([0-9]+)"', line)[1])
            result[f"accepted_pos_{position}"] += float(line.split()[-1])
    return result


def position_rates(delta, width):
    rounds = delta["vllm:spec_decode_num_drafts_total"]
    counts = [delta[f"accepted_pos_{i}"] for i in range(width)]
    previous = [rounds, *counts[:-1]]
    if (
        rounds <= 0
        or delta["vllm:spec_decode_num_draft_tokens_total"] != rounds * width
        or sum(counts) != delta["vllm:spec_decode_num_accepted_tokens_total"]
        or any(a > b or a < 0 for a, b in zip(counts, previous, strict=True))
    ):
        raise ValueError(f"Inconsistent per-position counts: {delta}")
    return dict(
        accepted_counts=counts,
        through=[n / rounds for n in counts],
        conditional=[n / d if d else None for n, d in zip(counts, previous, strict=True)],
    )


async def request(client, prompt, length, seed, probe=False):
    params = dict(
        model="mochi",
        prompt=prompt,
        max_tokens=length,
        temperature=0 if probe else 0.7,
        top_p=1.0,
        ignore_eos=True,
        seed=seed,
    )
    if probe:
        params.update(logprobs=5, return_tokens_as_token_ids=True)
    async with client.post(ENDPOINT + "/v1/completions", json=params) as response:
        if response.status != 200:
            raise RuntimeError(f"request failed {response.status}")
        r = await response.json()
    if r["usage"]["completion_tokens"] != length or r["usage"]["prompt_tokens"] != len(prompt):
        raise ValueError(f"work mismatch {r['usage']} vs {len(prompt)} {length}")
    if probe:
        return r["choices"][0]["logprobs"]["top_logprobs"][0]
    return time.monotonic()


def compare(ref, probe):
    common = []
    gaps = []
    for a, b in zip(ref, probe, strict=True):
        best = max(a, key=a.get)
        observed = max(b, key=b.get)
        common.append(best == observed)
        gaps.append(abs(a[best] - b.get(best, -100.0)))
        if observed != best and a[best] - a.get(observed, -100.0) > 0.35:
            raise ValueError("Greedy choice outside the reference near-tie tolerance")
    audit = dict(
        n=len(probe),
        argmax_agreement=statistics.mean(common),
        max_abs_logp=max(gaps),
        mean_abs_logp=statistics.mean(gaps),
    )
    print("CHECK", audit, flush=True)
    assert audit["argmax_agreement"] >= 0.90 and audit["mean_abs_logp"] <= 0.10 and max(gaps) <= 0.5
    return audit


def summarize(work, times):
    total = sum(sum(g["lengths"]) for g in work)
    groups = [max(times[i : i + 8]) for i in range(0, len(times), 8)]
    assert len(times) == 128 and len(groups) == 16
    return dict(
        output_tokens=total,
        makespan=max(times),
        tokens_per_second=total / max(times),
        sequence_p50=statistics.median(times),
        sequence_p95=statistics.quantiles(times, n=20, method="inclusive")[-1],
        group_p50=statistics.median(groups),
        slowest_group=max(groups),
    )


async def measure(arm, run, alive, output, fingerprint):
    blob = StoragePath(output + "/panel.json").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == fingerprint
    work = json.loads(blob)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=160), timeout=aiohttp.ClientTimeout(total=1100)
    ) as client:
        async with asyncio.timeout(1050):
            while True:
                alive()
                try:
                    async with client.get(ENDPOINT + "/health", timeout=aiohttp.ClientTimeout(total=5)) as r:
                        if r.status == 200:
                            break
                except (TimeoutError, aiohttp.ClientConnectionError):
                    pass
                await asyncio.sleep(3)
        print("READY", arm, flush=True)
        # Identical next-token comparisons on prompt and intermediate contexts.
        prompts = [p for g in work for p in (g["prompt"], g["prompt"][: max(1, len(g["prompt"]) // 2)])]
        probes = await asyncio.gather(*(request(client, p, 1, 500 + i, True) for i, p in enumerate(prompts)))
        assert all(len(row) >= 5 and all(math.isfinite(v) for v in row.values()) for row in probes)
        reference = arm == "tp1" and not StoragePath(output + "/baseline.json").exists()
        if reference:
            check = dict(reference=True, n=len(probes))
        else:
            baseline = json.loads(StoragePath(output + "/baseline.json").read_bytes())
            assert baseline["panel"] == fingerprint
            check = compare(baseline["probes"], probes)
        await asyncio.gather(*(request(client, g["prompt"], 32, 2000 + i) for i, g in enumerate(work) for _ in range(4)))
        await asyncio.sleep(6)
        before = await counters(client)
        print("TIMING", arm, fingerprint, before, flush=True)
        started = time.monotonic()
        ends = await asyncio.gather(
            *(
                request(client, g["prompt"], n, 3000 + i * 8 + j)
                for i, g in enumerate(work)
                for j, n in enumerate(g["lengths"])
            )
        )
        times = [t - started for t in ends]
        summary = summarize(work, times)
        await asyncio.sleep(7)
        delta = await counters(client) - before
        print("COUNTERS", dict(delta), flush=True)
        plan = ARMS[arm]
        summary.update(gpus=plan.gpus, proposals=plan.proposals, backend=plan.backend)
        if plan.proposals:
            drafted = delta["vllm:spec_decode_num_draft_tokens_total"]
            assert drafted > 0, "No draft telemetry"
            accepted = delta["vllm:spec_decode_num_accepted_tokens_total"]
            attempts = delta["vllm:spec_decode_num_drafts_total"]
            if not 0 <= accepted <= drafted or attempts <= 0:
                raise ValueError(f"Inconsistent draft counters {delta}")
            summary.update(position_rates(delta, plan.proposals))
            print("POSITIONS", arm, summary["through"], summary["conditional"], flush=True)
            summary.update(acceptance=accepted / drafted, accepted_per_draft=accepted / attempts)
        report = dict(arm=arm, panel=fingerprint, summary=summary, check=check, times=times, counters=dict(delta))
        print("RESULT", json.dumps({**summary, "arm": arm}), flush=True)
        save(output, arm + "-" + run, report)
        if reference:
            save(output, "baseline", dict(panel=fingerprint, probes=probes, run=run))


def serve(arm, run, output, fingerprint, model, draft):
    tp = int(arm[2])
    with iris_vllm_launch(
        ServingGeometry(
            tensor_parallel_size=tp, data_parallel_size=ARMS[arm].gpus // tp, pipeline_parallel_size=1, gpus_per_task=4
        )
    ) as launch:
        args = command(arm, launch, model, draft)
        print("LAUNCH", arm, launch.task_index, launch.extra_cli_args, flush=True)
        proc = subprocess.Popen(args, env={**os.environ, **launch.subprocess_env}, start_new_session=True)

        def alive():
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited {proc.returncode}")

        try:
            if launch.is_leader:
                with iris_vllm_followers(launch):
                    asyncio.run(measure(arm, run, alive, output, fingerprint))
            else:
                wait_for_iris_vllm_shutdown(launch, alive, maximum_poll_seconds=3)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
        if not launch.is_leader:
            notify_iris_vllm_stopped(launch)


if __name__ == "__main__":
    serve(*sys.argv[1:])
