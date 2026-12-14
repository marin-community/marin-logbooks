# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay DS4 and plain outputs against one plain teacher on a single EP16 allocation."""

import asyncio
import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from dataclasses import replace
from pathlib import Path

import aiohttp
from marin.inference.config import ServingGeometry
from marin.inference.iris_vllm import (
    iris_gang_coordinator,
    iris_vllm_followers,
    iris_vllm_launch,
    notify_iris_vllm_stopped,
    wait_for_iris_vllm_shutdown,
)
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.mochi_assets import (
    MOCHI_TOKENIZER_REVISION,
    MOCHI_TOKENIZER_URI,
)

from .decode_plan import ARMS
from .prefill import prefill_diagnostic
from .val_checks import LIMIT, STOP, K, analyze, calibration_by_regime, parse_generation, plan, prompts, replay_gaps

FINGERPRINT = "475d21280e6f1f48a68587b4d5d1d92c92a83f38913303fd2871418b2c90f7e4"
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
        str(Path(__file__).resolve().parent / "serve_decode.sh"),
        arm,
        model,
        "--served-model-name",
        "mochi",
        "--host",
        "127.0.0.1",
        "--port",
        "8011",
        "--tokenizer",
        MOCHI_TOKENIZER_URI,
        "--tokenizer-revision",
        MOCHI_TOKENIZER_REVISION,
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
        "0.90",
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
        "--enable-return-routed-experts",
        "--logprobs-mode",
        "processed_logprobs",
        "--async-scheduling",
        "--no-enable-log-requests",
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
        args.extend(
            [
                "--speculative-config",
                json.dumps(spec),
                "--scheduler-cls",
                f"{__package__}.val_scheduler.ValidationScheduler",
            ]
        )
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


def request(draw, prefix, ident, reference=None):
    body = dict(
        model="mochi",
        prompt=prefix,
        request_id=ident,
        add_special_tokens=False,
        return_token_ids=True,
        return_tokens_as_token_ids=True,
        top_p=1.0,
        top_k=-1,
        skip_special_tokens=False,
        seed=draw.seed,
    )
    if reference is not None:
        body.update(
            prompt=prefix + reference.tokens,
            max_tokens=1,
            temperature=1.0,
            prompt_logprobs=K,
            routed_experts_prompt_start=len(prefix) - 1,
        )
    else:
        body.update(
            temperature=draw.temperature, min_tokens=draw.min_tokens, logprobs=K, stop_token_ids=STOP, max_tokens=LIMIT
        )
    return body


async def complete(client, body):
    async with client.post(
        ENDPOINT + "/v1/completions", json=body, headers={"X-Request-Id": body["request_id"]}
    ) as response:
        if response.status != 200:
            # Error bodies and prompts can include private text.
            raise RuntimeError(f"Completion failed with HTTP {response.status} on {body['request_id']}")
        return await response.json()


async def collect(client, contexts, arm, reference=None):
    # A teacher pass returns full prompt routing and logprobs. Bound memory on both sides.
    limit = asyncio.Semaphore(4 if reference is not None else 96)

    async def one(draw):
        async with limit:
            prefix = contexts[draw.group]
            seq = None if reference is None else reference[draw.ordinal]
            tag = ("teacher" + arm) if reference is not None else ("ds" if arm == "tp1ds4" else "plain")
            response = await complete(client, request(draw, prefix, f"val{tag}{draw.ordinal:04d}", seq))
            return (
                parse_generation(response, prefix)
                if seq is None
                else replay_gaps(response, prefix, seq, draw.temperature)
            )

    draws = plan()
    if reference is None:
        return await asyncio.gather(*(one(d) for d in draws))

    # Include both probes in the final comparison, keeping the original ordinal order.
    async def replay(draw):
        try:
            value = await one(draw)
        except (aiohttp.ClientError, TimeoutError) as exc:
            print("TEACHER_TRANSPORT", arm, draw.ordinal, type(exc).__name__, flush=True)
            try:
                async with client.get(ENDPOINT + "/health", timeout=aiohttp.ClientTimeout(total=5)) as health:
                    print("TEACHER_HEALTH", health.status, flush=True)
            except (aiohttp.ClientError, TimeoutError) as health_error:
                print("TEACHER_HEALTH", type(health_error).__name__, flush=True)
            raise RuntimeError("Teacher request failed") from None
        return draw.ordinal, value

    ordered = sorted(draws, key=lambda draw: len(contexts[draw.group]) + len(reference[draw.ordinal].tokens))
    results = {}
    for draw in (ordered[0], ordered[-1]):
        ordinal, value = await replay(draw)
        results[ordinal] = value
        print("TEACHER_PROBE", arm, ordinal, len(value), flush=True)
    pending = [d for d in draws if d.ordinal not in results]
    for start in range(0, len(pending), 16):
        results.update(await asyncio.gather(*(replay(d) for d in pending[start : start + 16])))
        print("TEACHER_PROGRESS", arm, len(results), flush=True)
    return [results[d.ordinal] for d in draws]


async def measure(arm, contexts, trajectories, gaps, alive):
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(force_close=True), timeout=aiohttp.ClientTimeout(total=900)
    ) as client:
        async with asyncio.timeout(1250):
            while True:
                alive()
                try:
                    async with client.get(ENDPOINT + "/health", timeout=aiohttp.ClientTimeout(total=5)) as reply:
                        if reply.status == 200:
                            break
                except (TimeoutError, aiohttp.ClientConnectionError):
                    pass
                await asyncio.sleep(3)
        print("READY", arm, flush=True)
        before = await counters(client)
        trajectories[arm] = await collect(client, contexts, arm)
        print("GENERATED", arm, sum(len(t.tokens) for t in trajectories[arm]), flush=True)
        print("SAMPLING", arm, json.dumps(calibration_by_regime(trajectories[arm])), flush=True)
        if arm == "tp1":
            # A fresh transport keeps the generation pool out of the score replay.
            async with aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=4, force_close=True), timeout=aiohttp.ClientTimeout(total=180)
            ) as teacher:
                for name, seqs in trajectories.items():
                    gaps[name] = await collect(teacher, contexts, name, seqs)
                    print("REPLAYED", name, len(gaps[name]), flush=True)
        await asyncio.sleep(10)
        delta = await counters(client) - before
        if delta["vllm:num_preemptions_total"]:
            raise ValueError("Preemption invalidates validation")
        return delta


def reconcile(receipts, counters, seqs):
    events = {}
    for host in receipts:
        for ordinal, bursts in host.items():
            i = int(ordinal)
            if i in events:
                raise ValueError("Duplicate burst receipt")
            events[i] = bursts
    if set(events) != set(range(len(seqs))):
        raise ValueError("Missing burst receipts")
    rounds = [(w, n - 1) for bursts in events.values() for w, n, _ in bursts if w]
    expected = {
        "vllm:spec_decode_num_drafts_total": len(rounds),
        "vllm:spec_decode_num_draft_tokens_total": sum(w for w, _ in rounds),
        "vllm:spec_decode_num_accepted_tokens_total": sum(a for _, a in rounds),
    }
    for i in range(4):
        expected[f"accepted_pos_{i}"] = sum(a > i for _, a in rounds)
    if not rounds or any(counters.get(key, 0) != n for key, n in expected.items()):
        raise ValueError(f"Scheduler counters mismatch: {expected} vs {dict(counters)}")
    return events


def status_only(stream):
    # Server exception payloads and HTTP validation errors can contain full prompts.
    for line in stream:
        if error := re.search(
            rb"\b(RuntimeError|ValueError|TypeError|AssertionError|ImportError|OSError|OutOfMemoryError|"
            rb"KeyError|AttributeError|ModuleNotFoundError|FileNotFoundError|PermissionError|ValidationError|"
            rb"AcceleratorError|EngineDeadError|IndexError|ConnectionResetError|ZeroDivisionError|"
            rb"NotImplementedError|SyntaxError|TimeoutError):",
            line,
        ):
            print("VLLM_ERROR", error.group(1).decode("ascii"), flush=True)


def stop(proc):
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=15)


def serve(run, output, model, draft):
    blob = StoragePath(output + "/panel.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != FINGERPRINT:
        raise ValueError("Panel fingerprint mismatch")
    contexts = prompts(json.loads(blob))
    prefix = f"validate-{run}"
    trajectories = {}
    gaps = {}
    metrics = {}
    events = {}
    geometry = ServingGeometry(tensor_parallel_size=1, data_parallel_size=16, pipeline_parallel_size=1, gpus_per_task=4)
    with iris_vllm_launch(geometry) as launch, tempfile.TemporaryDirectory(dir=Path.cwd()) as wheel:
        for arm in ARMS:
            # A fresh coordinator prevents a follower reading the prior server's shutdown flag.
            stage = replace(launch, coordinator_name=f"{launch.coordinator_name}-{arm}")
            with iris_gang_coordinator(stage, launch.host_ip, launch.host_ip), tempfile.TemporaryDirectory() as tmp:
                print("START", arm, stage.task_index, flush=True)
                proc = subprocess.Popen(
                    command(arm, launch, model, draft),
                    env={
                        **os.environ,
                        **launch.subprocess_env,
                        "MOCHI_BURST_DIR": tmp,
                        "MOCHI_PRIVATE_VLLM": wheel,
                    },
                    start_new_session=True,
                    stdout=subprocess.PIPE,
                )
                reader = threading.Thread(target=status_only, args=(proc.stdout,), daemon=True)
                reader.start()

                def alive(proc=proc):
                    if proc.poll() is not None:
                        raise RuntimeError(f"vLLM exited {proc.returncode}")

                try:
                    if stage.is_leader:
                        with iris_vllm_followers(stage):
                            metrics[arm] = asyncio.run(measure(arm, contexts, trajectories, gaps, alive))
                    else:
                        wait_for_iris_vllm_shutdown(stage, alive, maximum_poll_seconds=2)
                finally:
                    stop(proc)
                    reader.join(timeout=5)
                if arm == "tp1ds4":
                    records = {p.stem: json.loads(p.read_text()) for p in Path(tmp).glob("*.json")}
                    save(output, f"{prefix}-widths-{stage.task_index}", records)
                if not stage.is_leader:
                    notify_iris_vllm_stopped(stage)
                elif arm == "tp1ds4":
                    receipts = [
                        json.loads(StoragePath(f"{output}/{prefix}-widths-{i}.json").read_bytes())
                        for i in range(stage.num_tasks)
                    ]
                    events = reconcile(receipts, metrics[arm], trajectories[arm])
                    print("DS4 receipts verified", len(events), flush=True)
        if launch.is_leader:
            report = analyze(trajectories, gaps, events)
            report["prefill_diagnostic"] = prefill_diagnostic(trajectories, gaps)
            report.update(panel=FINGERPRINT, counters=metrics, prompt_lengths=[len(p) for p in contexts])
            save(output, prefix, report)
            print("VALIDATION", report["findings"], flush=True)


if __name__ == "__main__":
    serve(*sys.argv[1:])
