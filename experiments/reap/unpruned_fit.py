# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check whether unpruned MXFP8 Mochi fits on two 8x H100 nodes (TP1, DP16, EP16), with dummy weights.

Run as an Iris job with two 8-GPU tasks. It reports memory, KV space, graph capture and rough decode speed.
At 0.9 GPU memory the KV cache holds about 101,500 tokens per GPU, so a 131,072-token context does not start.
"""

import subprocess

from marin.inference.config import ServingGeometry

from experiments.reap.h100_smoke import measure_decode, write_config
from experiments.reap.server import ROOT, gang_server, result

GEOMETRY = ServingGeometry(tensor_parallel_size=1, data_parallel_size=16, pipeline_parallel_size=1, gpus_per_task=8)


def main() -> None:
    model = ROOT / "unpruned"
    write_config(model, layers=48, experts=384, quantized=True)
    args = [
        "--load-format", "dummy", "--enable-expert-parallel", "--gpu-memory-utilization", "0.9",
        "--max-num-seqs", "64", "--max-model-len", "98304",
    ]  # fmt: skip
    with gang_server(GEOMETRY, "unpruned-2x8", model, args, startup_seconds=1800) as server:
        query = ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"]
        if server is not None:
            subprocess.run(query, check=False)
            measure_decode(server)
            result("UNPRUNED FIT DONE")


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    main()
