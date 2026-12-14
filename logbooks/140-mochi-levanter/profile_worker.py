# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Four-host profile driver. vLLM uses a loopback API, not an external serving endpoint."""

import asyncio
import contextlib
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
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

from .decode_worker import ENDPOINT, command, save


def args_for_arm(arm, launch, model):
    if arm not in ("tp1", "tp2"):
        raise ValueError(arm)
    args = command(arm, launch, model, "")
    args.extend(
        [
            "--worker-cls",
            f"{__package__}.profile_hooks.TraceWorker",
            "--scheduler-cls",
            f"{__package__}.profile_hooks.TraceScheduler",
            "--no-enable-log-requests",
        ]
    )
    return args


async def request(client, prompt, length, seed):
    params = dict(
        model="mochi", prompt=prompt, max_tokens=length, temperature=0.7, top_p=1.0, ignore_eos=True, seed=seed
    )
    async with client.post(ENDPOINT + "/v1/completions", json=params) as response:
        response.raise_for_status()
        usage = (await response.json())["usage"]
    if usage["completion_tokens"] != length or usage["prompt_tokens"] != len(prompt):
        raise ValueError("Unexpected decode length")
    return length


async def measure(alive, output, fingerprint):
    blob = StoragePath(output + "/panel.json").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == fingerprint
    work = json.loads(blob)
    assert len(work) == 16 and all(len(g["lengths"]) == 8 for g in work)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=160), timeout=aiohttp.ClientTimeout(total=400)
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
        await asyncio.gather(*(request(client, g["prompt"], 32, 2000 + i) for i, g in enumerate(work) for _ in range(4)))
        await asyncio.sleep(3)
        # Constant lengths guarantee an interior 128-sequence plateau after prefill, independent of EOS.
        result = await asyncio.gather(
            *(request(client, g["prompt"], 320, 3000 + i * 8 + j) for i, g in enumerate(work) for j in range(8))
        )
        assert len(result) == 128 and sum(result) == 40960
        print("PROFILE_WORK", fingerprint, len(result), sum(result), flush=True)
        await asyncio.sleep(2)


def serve(arm, run, output, fingerprint, model):
    tp = int(arm[2])
    geom = ServingGeometry(
        tensor_parallel_size=tp, data_parallel_size=16 // tp, pipeline_parallel_size=1, gpus_per_task=4
    )
    with tempfile.TemporaryDirectory() as tmp, iris_vllm_launch(geom) as launch:
        args = args_for_arm(arm, launch, model)
        env = {**os.environ, **launch.subprocess_env, "MOCHI_TRACE_DIR": tmp}
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.getcwd(), env.get("PYTHONPATH")]))
        proc = subprocess.Popen(args, env=env, start_new_session=True)

        def alive():
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited {proc.returncode}")

        try:
            if launch.is_leader:
                with iris_vllm_followers(launch):
                    asyncio.run(measure(alive, output, fingerprint))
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
        gpu = [json.loads(path.read_bytes()) for path in sorted(Path(tmp).glob("gpu-*.json"))]
        cpu = [json.loads(path.read_bytes()) for path in sorted(Path(tmp).glob("scheduler-*.json"))]
        print("RANK_COVERAGE", launch.task_index, [r["ep"] for r in gpu], [r["dp"] for r in cpu], flush=True)
        save(
            output,
            f"profile-{arm}-{run}-{launch.task_index}",
            dict(arm=arm, host=launch.task_index, panel=fingerprint, gpu=gpu, cpu=cpu),
        )
        if len(gpu) != 4 or len(cpu) != 4 // tp:
            raise RuntimeError("Missing rank report; inspect profile receipts before further attempts")


if __name__ == "__main__":
    serve(*sys.argv[1:])
