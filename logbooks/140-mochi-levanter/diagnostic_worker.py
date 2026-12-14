# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One TP1 EP16 vLLM server for the capacity ramp or observed panel. The HTTP listener is loopback only."""

import asyncio
import contextlib
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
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

from .capacity_plan import WINDOWS, Schedule
from .capacity_worker import run as run_capacity
from .decode_plan import ARMS
from .decode_worker import ENDPOINT, command, compare, counters, position_rates, request, save, summarize


def server_args(arm, launch, model, draft):
    args = command(arm, launch, model, draft)
    if arm == "tp1ds4":
        args[1] = str(Path(__file__).with_name("serve_tree.sh"))
        args.extend(["--worker-cls", f"{__package__}.tree_worker.TreeWorker"])
    args.append("--no-enable-log-requests")
    return args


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
        summary.update(gpus=ARMS[arm].gpus, proposals=ARMS[arm].proposals, backend=ARMS[arm].backend)
        await asyncio.sleep(7)
        delta = await counters(client) - before
        print("COUNTERS", dict(delta), flush=True)
        if ARMS[arm].proposals:
            drafted = delta["vllm:spec_decode_num_draft_tokens_total"]
            assert drafted > 0, "No draft telemetry"
            accepted = delta["vllm:spec_decode_num_accepted_tokens_total"]
            attempts = delta["vllm:spec_decode_num_drafts_total"]
            if not 0 <= accepted <= drafted or attempts <= 0:
                raise ValueError(f"Inconsistent draft counters {delta}")
            summary.update(position_rates(delta, ARMS[arm].proposals))
            print("POSITIONS", arm, summary["through"], summary["conditional"], flush=True)
            summary.update(acceptance=accepted / drafted, accepted_per_draft=accepted / attempts)
        report = dict(arm=arm, panel=fingerprint, summary=summary, check=check, counters=dict(delta))
        print("RESULT", json.dumps({**summary, "arm": arm}), flush=True)
        if delta["vllm:num_preemptions_total"]:
            raise ValueError("Preemption invalidates prefill offsets")
        save(output, f"tree-{arm}-{run}-panel", report)


def wait_receipts(output, names, alive, timeout):
    # All ranks must flush while the whole EP group is alive. A follower exiting early
    # can cause peers to stop before receiving the local drain signal.
    deadline = time.monotonic() + timeout
    for name in names:
        path = StoragePath(f"{output}/{name}.json")
        while not path.exists():
            alive()
            if time.monotonic() > deadline:
                raise TimeoutError("Missing decode receipts")
            time.sleep(3)


def drain(output, tmp, task, arm, run, alive):
    root = Path(tmp)
    (root / "drain").touch(exist_ok=False)
    deadline = time.monotonic() + 45
    while len(list(root.glob("ep-*.json"))) < 4:
        alive()
        if time.monotonic() > deadline:
            raise TimeoutError("Missing EP receipts")
        time.sleep(0.25)
    reports = [json.loads(p.read_bytes()) for p in sorted(root.glob("ep-*.json"))]
    if len(reports) != 4:
        raise ValueError("Expected four rank receipts")
    save(output, f"tree-{arm}-{run}-host-{task}", reports)


def serve(arm, run, output, fingerprint, model, draft, window, deadline):
    if arm not in {"tp1ds4", "tp1ds2", "tp1"}:
        raise ValueError("Expected the DS4 observer or TP1 capacity measurement")
    tree = arm == "tp1ds4"
    if not tree:
        if window not in WINDOWS:
            raise ValueError("Unexpected capacity window")
        Schedule.from_remaining(time.monotonic(), float(deadline) - time.time())
    tp = int(arm[2])
    with (
        tempfile.TemporaryDirectory() as tmp,
        iris_vllm_launch(
            ServingGeometry(
                tensor_parallel_size=tp,
                data_parallel_size=ARMS[arm].gpus // tp,
                pipeline_parallel_size=1,
                gpus_per_task=4,
            )
        ) as launch,
    ):
        env = {**os.environ, **launch.subprocess_env}
        if tree:
            blob = StoragePath(output + "/panel.json").read_bytes()
            assert hashlib.sha256(blob).hexdigest() == fingerprint
            lengths = [n for g in json.loads(blob) for n in g["lengths"]]
            Path(tmp, "caps.json").write_text(json.dumps(lengths))
            env["MOCHI_TREE_DIR"] = tmp
        args = server_args(arm, launch, model, draft)
        print("LAUNCH", arm, launch.task_index, launch.extra_cli_args, flush=True)
        proc = subprocess.Popen(args, env=env, start_new_session=True)

        def alive():
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited {proc.returncode}")

        try:
            if launch.is_leader:
                with iris_vllm_followers(launch):
                    if tree:
                        asyncio.run(measure(arm, run, alive, output, fingerprint))
                        drain(output, tmp, launch.task_index, arm, run, alive)
                        wait_receipts(
                            output, [f"tree-{arm}-{run}-host-{i}" for i in range(1, launch.num_tasks)], alive, 90
                        )
                    else:
                        asyncio.run(run_capacity(run, arm, window, float(deadline), alive, output, fingerprint))
            else:
                if tree:
                    wait_receipts(output, [f"tree-{arm}-{run}-panel"], alive, 2300)
                    drain(output, tmp, launch.task_index, arm, run, alive)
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
