# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Start Mochi-shaped vLLM servers for the REAP jobs, on one node or across an Iris gang."""

import contextlib
import json
import os
import re
import signal
import subprocess
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import requests
from marin.inference.config import ServingGeometry
from marin.inference.iris_vllm import (
    iris_vllm_followers,
    iris_vllm_launch,
    notify_iris_vllm_stopped,
    wait_for_iris_vllm_shutdown,
)
from marin.inference.vllm_server import IsolatedCudaVllm, VllmType, _vllm_env

ROOT = Path(os.environ.get("SMOKE_ROOT", "/tmp/reap-smoke"))
TOKENIZER = ("marin-community/marin-tokenizer-tools", "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09")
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
COMPILE_JOBS = "24"
"""FlashInfer compiles its GB200 kernels at startup, one job per host core by default, at 2-3 GB each."""
LOG_LINES = re.compile(
    r"MoE backend|KV cache size|KV cache memory|Maximum concurrency|[Gg]raph captur|Model loading took|"
    r"Error|ERROR|out of memory|enforce|estimated maximum|Application startup complete"
)


def result(*parts: object) -> None:
    print("SMOKE_RESULT", *parts, flush=True)


def log_host_memory(seconds: float = 10) -> None:
    """Print the container's memory by kind, and its largest processes, whenever the total grows by 20 GB."""

    def watch() -> None:
        peak = 0
        while True:
            stat = dict(line.split() for line in Path("/sys/fs/cgroup/memory.stat").read_text().splitlines())
            used = int(Path("/sys/fs/cgroup/memory.current").read_text())
            if used > peak + 20e9:
                peak = used
                kinds = {kind: round(int(stat[kind]) / 1e9) for kind in ("anon", "file", "shmem", "kernel")}
                sizes = []
                for status in Path("/proc").glob("[0-9]*/status"):
                    with contextlib.suppress(OSError):
                        fields = dict(line.split(":", 1) for line in status.read_text().splitlines() if ":" in line)
                        sizes.append((int(fields.get("VmRSS", "0 kB").split()[0]) // 10**6, fields["Name"].strip()))
                result(f"host memory {used / 1e9:.0f} GB", kinds, sorted(sizes, reverse=True)[:4])
            time.sleep(seconds)

    threading.Thread(target=watch, daemon=True).start()


class Server:
    def __init__(
        self,
        name: str,
        model: Path | str,
        port: int,
        gpus: str,
        args: Sequence[str],
        *,
        environment: Mapping[str, str] | None = None,
        splitting_ops: Sequence[str] = (),
        max_num_batched_tokens: int = 2048,
    ) -> None:
        launcher = IsolatedCudaVllm(source=VllmType.MARIN_FORK)
        self.name, self.url = name, f"http://127.0.0.1:{port}"
        ROOT.mkdir(parents=True, exist_ok=True)
        self.log = ROOT / f"{name}.log"
        compilation = {**COMPILATION, "splitting_ops": [*COMPILATION["splitting_ops"], *splitting_ops]}
        command = [
            *launcher.command(), "serve", str(model), "--port", str(port), "--served-model-name", "smoke",
            "--tokenizer", TOKENIZER[0], "--tokenizer-revision", TOKENIZER[1],
            "--compilation-config", json.dumps(compilation),
            "--max-num-batched-tokens", str(max_num_batched_tokens), *args,
        ]  # fmt: skip
        self.started = time.monotonic()
        self.process = subprocess.Popen(
            command,
            env={
                **_vllm_env(),
                **launcher.env(),
                "MAX_JOBS": COMPILE_JOBS,
                **(environment or {}),
                "CUDA_VISIBLE_DEVICES": gpus,
            },
            stdout=self.log.open("w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def wait(self, timeout: float) -> bool:
        while time.monotonic() - self.started < timeout and self.process.poll() is None:
            try:
                if requests.get(f"{self.url}/health", timeout=5).ok:
                    result(self.name, "ready after", round(time.monotonic() - self.started), "s")
                    return True
            except requests.RequestException:
                pass
            time.sleep(3)
        result(self.name, "NOT READY, exit", self.process.poll())
        return False

    def report(self, tail: int = 0) -> None:
        lines = self.log.read_text(errors="replace").splitlines()
        seen: set[str] = set()
        for line in lines:
            key = re.sub(r"[\d.:,\-]+|\(.*?pid=.*?\)", "", line)
            if LOG_LINES.search(line) and key not in seen and len(seen) < 60:
                seen.add(key)
                print("  ", self.name, "|", line[:300], flush=True)
        for line in lines[-tail:] if tail else []:
            print("  ", self.name, "tail |", line[:300], flush=True)

    def complete(self, prompt: list[int], *, headers: Mapping[str, str] | None = None, **options) -> dict:
        body = {"model": "smoke", "prompt": prompt, "temperature": 0, "ignore_eos": True, **options}
        response = requests.post(f"{self.url}/v1/completions", json=body, headers=headers, timeout=900)
        response.raise_for_status()
        return response.json()

    def stop(self) -> None:
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)

    def check_alive(self) -> None:
        if self.process.poll() is not None:
            raise RuntimeError(f"{self.name} exited with {self.process.returncode}")


@contextlib.contextmanager
def gang_server(
    geometry: ServingGeometry,
    name: str,
    model: Path | str,
    args: Sequence[str],
    *,
    startup_seconds: float,
    environment: Mapping[str, str] | None = None,
    **options,
) -> Iterator[Server | None]:
    """Serve one model across the gang. The leader gets the ready server; followers get None after shutdown."""
    with iris_vllm_launch(geometry) as launch:
        server = Server(
            name,
            model,
            8300,
            ",".join(str(index) for index in range(geometry.gpus_per_task)),
            [*args, *launch.extra_cli_args],
            environment={
                "VLLM_ENGINE_READY_TIMEOUT_S": str(int(startup_seconds)),
                **launch.subprocess_env,
                **(environment or {}),
            },
            **options,
        )
        try:
            if not launch.is_leader:
                try:
                    wait_for_iris_vllm_shutdown(launch, server.check_alive)
                except BaseException:
                    server.report(tail=40)
                    raise
                server.report()
                server.stop()
                notify_iris_vllm_stopped(launch)
                yield None
                return
            with iris_vllm_followers(launch):
                if not server.wait(startup_seconds):
                    server.report(tail=60)
                    raise RuntimeError(f"{name} did not start")
                server.report()
                yield server
        finally:
            server.stop()
