# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Next-token loss of one MXFP8 checkpoint on the held-out calibration sequences, over trained tokens only.

``run`` serves the checkpoint and writes one loss per sequence. ``compare`` prints every checkpoint
beside the full model. A sequence counts once, whatever its length, so long agentic ones do not dominate.
"""

import argparse
import concurrent.futures
import contextlib
import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from marin.inference.config import ServingGeometry
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.log_setup import configure_logging

from experiments.reap.server import Server, gang_server, result
from experiments.reap.vllm_plugin.reap_silence import LAYERS_ENV, MARKER

GEOMETRY = ServingGeometry(tensor_parallel_size=1, data_parallel_size=8, pipeline_parallel_size=1, gpus_per_task=4)
RESAMPLES = 10_000
PLUGIN = Path(__file__).with_name("vllm_plugin")


def token_losses(tokens: list[int], trained: list[bool], entries: list[dict | None]) -> np.ndarray:
    """Losses of the trained tokens; ``trained[i]`` marks that position ``i`` predicts one, namely ``i + 1``."""
    predicted = zip(tokens[1:], entries[1:], trained[:-1], strict=True)
    return np.array([-entry[str(token)]["logprob"] for token, entry, wanted in predicted if wanted])


def measure(server: Server, row: dict) -> dict:
    tokens = row["input_ids"]
    choice = server.complete(tokens, max_tokens=1, prompt_logprobs=0)["choices"][0]
    losses = token_losses(tokens, row["trained"], choice["prompt_logprobs"])
    return {"category": row["category"], "loss": float(losses.mean()), "tokens": len(losses)}


@contextlib.contextmanager
def checkpoint_server(model: str, context: int, silence_layers: list[int]) -> Iterator[Server | None]:
    """Serve one MXFP8 checkpoint on 8 GB200 GPUs, without the routed experts of ``silence_layers``."""
    serve_args = [
        "--enable-expert-parallel", "--moe-backend=deep_gemm", "--gpu-memory-utilization", "0.85",
        "--max-num-seqs", "8", "--max-model-len", str(context), "--no-enable-prefix-caching",
        "--model-loader-extra-config", json.dumps({"distributed": True, "concurrency": 4, "memory_limit": 16 << 30}),
    ]  # fmt: skip
    environment = {"VLLM_USE_NCCL_SYMM_MEM": "0", "RUNAI_STREAMER_MEMORY_LIMIT": str(16 << 30)}
    if silence_layers:
        environment[LAYERS_ENV] = ",".join(map(str, silence_layers))
        environment["PYTHONPATH"] = os.pathsep.join(filter(None, (str(PLUGIN), os.environ.get("PYTHONPATH"))))
    with gang_server(GEOMETRY, "held-out", model, serve_args, startup_seconds=3000, environment=environment) as server:
        if server is not None:
            silenced = server.log.read_text(errors="replace").count(MARKER)
            if silenced != (GEOMETRY.gpus_per_task if silence_layers else 0):
                raise RuntimeError(f"{silenced} workers on this host silenced their layers")
        yield server


def run(args: argparse.Namespace) -> None:
    with StoragePath(args.held_out).open("rb") as stream:
        rows = pq.read_table(stream, columns=["category", "input_ids", "trained"]).to_pylist()
    with checkpoint_server(args.model, 16_640, args.silence_layers) as server:
        if server is None:
            return
        with concurrent.futures.ThreadPoolExecutor(2 * GEOMETRY.data_parallel_size) as pool:
            losses = list(pool.map(lambda row: measure(server, row), rows))
    StoragePath(args.output).write_text(json.dumps(losses))
    result(f"HELD OUT DONE {len(losses)} sequences, mean loss {np.mean([item['loss'] for item in losses]):.4f}")


def paired_interval(first: np.ndarray, second: np.ndarray) -> tuple[float, float, float]:
    """Mean of ``first - second`` over the same sequences, with its 95% bootstrap interval."""
    gap = first - second
    draws = np.random.default_rng(0).integers(0, len(gap), (RESAMPLES, len(gap)))
    low, high = np.quantile(gap[draws].mean(1), [0.025, 0.975])
    return float(gap.mean()), float(low), float(high)


def compare(args: argparse.Namespace) -> None:
    urls = dict(pair.split("=", 1) for pair in args.runs)
    tables = {name: json.loads(StoragePath(url).read_bytes()) for name, url in urls.items()}
    loss = {name: np.array([item["loss"] for item in table]) for name, table in tables.items()}
    full = next(iter(tables))
    categories = np.array([item["category"] for item in tables[full]])
    if any([item["category"] for item in table] != categories.tolist() for table in tables.values()):
        raise ValueError("the runs do not hold the same sequences")
    for name, values in loss.items():
        gap, low, high = paired_interval(values, loss[full])
        by_category = {
            str(item): round(float((values - loss[full])[categories == item].mean()), 3)
            for item in np.unique(categories)
        }
        result(f"{name}: loss {values.mean():.4f}, above {full} by {gap:.4f} [{low:.4f}, {high:.4f}]", by_category)
    for size in ("288", "192"):
        if f"total-{size}" in loss and f"mean-{size}" in loss:
            result(f"total-{size} minus mean-{size}", paired_interval(loss[f"total-{size}"], loss[f"mean-{size}"]))


def main() -> None:
    configure_logging(level=logging.INFO)
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    runner = commands.add_parser("run")
    for name in ("--model", "--held-out", "--output"):
        runner.add_argument(name, required=True)
    runner.add_argument("--silence-layers", type=int, nargs="*", default=[], help="Switch off their routed experts.")
    runner.set_defaults(call=run)
    comparer = commands.add_parser("compare")
    comparer.add_argument("runs", nargs="+", help="NAME=URL, the full model first.")
    comparer.set_defaults(call=compare)
    args = parser.parse_args()
    configure_coreweave_s3()
    args.call(args)


if __name__ == "__main__":
    main()
