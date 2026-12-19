# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch disjoint local workers for the fixed-cohort GPU replay."""

import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

STARTUP_TIMEOUT = 1800
SHUTDOWN_TIMEOUT = 45


def wait_ready(workers: list[subprocess.Popen], outputs: list[Path]) -> list[str]:
    deadline = time.monotonic() + STARTUP_TIMEOUT
    ready = [folder / "ready" for folder in outputs]
    while time.monotonic() < deadline:
        for rank, worker in enumerate(workers):
            if worker.poll() is not None:
                raise RuntimeError(
                    f"Replica {rank} exited with {worker.returncode}. See {outputs[rank] / 'worker.log'}"
                )
        if all(marker.is_file() and marker.stat().st_size for marker in ready):
            return [marker.read_text() for marker in ready]
        time.sleep(1)
    raise TimeoutError("Snowball replicas did not finish warmup before the startup deadline")


@contextmanager
def native_servers(
    weights: Path,
    output: Path,
    devices: list[str],
    *,
    accelerator: str,
    host: str,
    width: int,
    retained_prompts: int,
    max_seqs_in_prefill: int,
    kv_cache_contexts: int,
    rollout: bool = False,
):
    folders = [output / f"replica-{rank}" for rank in range(len(devices) // width)]
    workers = []
    try:
        for rank, folder in enumerate(folders):
            folder.mkdir()
            start = rank * width
            environment = os.environ | {
                "CUDA_VISIBLE_DEVICES": ",".join(devices[start : start + width]),
                "IRIS_OUTPUT_DIR": str(folder),
                "JAX_PLATFORMS": "cuda,cpu",
                "XLA_PYTHON_CLIENT_MEM_FRACTION": ".95",
            }
            command = [
                sys.executable,
                str(Path(__file__).with_name("gpu_worker.py")),
                "--host",
                host,
                "--accelerator",
                f"{accelerator}x{width}",
                "--weights",
                str(weights),
                "--ready-file",
                str(folder / "ready"),
                "--kv-cache-contexts",
                str(kv_cache_contexts),
                "--max-seqs-in-prefill",
                str(max_seqs_in_prefill),
                "--max-retained-prompts",
                str(retained_prompts),
            ]
            if rollout:
                command.append("--rollout")
            with (folder / "worker.log").open("w") as log:
                workers.append(subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT))
        yield wait_ready(workers, folders)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            try:
                worker.wait(timeout=SHUTDOWN_TIMEOUT)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
