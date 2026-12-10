# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch two disjoint rank-local Snowball EP4 workers for the AgentX replay."""

import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from experiments.evaluation.knotmeter.replicated_h100_probe import wait_ready

H100_COUNT = 8
GPUS_PER_REPLICA = 4
WORKER_OPTIONS = (
    "--accelerator",
    "h100x4",
    "--attention",
    "gpu",
    "--decode-layers",
    "unrolled_split_cache",
    "--decode-experts",
    "separate",
    "--decode-token-layout",
    "packed",
    "--kv-sharding",
    "expert_local",
    "--kv-append",
    "separate",
    "--window-cache-pages",
    "4096",
    "--prefix-cache",
    "recent_prompts",
    "--concurrency",
    "32",
    "--max-tokens-per-round",
    "32",
    "--max-rounds",
    "16",
    "--max-unrolled-prefill-tokens",
    "65536",
    "--prefill-buckets",
    "512",
    "1024",
    "2048",
    "4096",
    "8192",
    "16384",
    "32768",
)


@contextmanager
def native_servers(
    weights: Path,
    output: Path,
    _client_concurrency: int,
    devices: list[str],
    *,
    retained_prompts: int | None = None,
    max_seqs_in_prefill: int = 4,
    kv_cache_contexts: int = 16,
):
    folders = [output / f"replica-{rank}" for rank in range(H100_COUNT // GPUS_PER_REPLICA)]
    workers = []
    try:
        for rank, folder in enumerate(folders):
            folder.mkdir()
            start = rank * GPUS_PER_REPLICA
            environment = os.environ | {
                "CUDA_VISIBLE_DEVICES": ",".join(devices[start : start + GPUS_PER_REPLICA]),
                "IRIS_OUTPUT_DIR": str(folder),
                "JAX_PLATFORMS": "cuda,cpu",
                "XLA_PYTHON_CLIENT_MEM_FRACTION": ".95",
            }
            command = [
                sys.executable,
                "-m",
                "experiments.evaluation.knotmeter.native_snowball_probe",
                "--weights",
                str(weights),
                "--ready-file",
                str(folder / "ready"),
                *WORKER_OPTIONS,
                "--kv-cache-contexts",
                str(kv_cache_contexts),
                "--max-seqs-in-prefill",
                str(max_seqs_in_prefill),
            ]
            if retained_prompts is not None:
                command.extend(("--max-retained-prompts", str(retained_prompts)))
            with (folder / "worker.log").open("w") as log:
                workers.append(subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT))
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
