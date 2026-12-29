# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the calibration prompts through BF16 Mochi and keep what the routers chose and the experts read.

Run as an Iris job with four 4x GB200 tasks (TP1, DP16, EP16). Each data-parallel rank gets one whole
prompt per step, with prompts of similar length on all ranks. Records come from ``vllm_plugin``; every
task uploads its ranks' files after the server stops.
"""

import argparse
import concurrent.futures
import json
import logging
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from marin.inference.config import ServingGeometry
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

from experiments.post_training.mochi_assets import MOCHI_STEP_400407_EXPORT
from experiments.reap.mix import SAMPLES_PER_PROMPT
from experiments.reap.server import Server, gang_server, log_host_memory, result
from experiments.reap.vllm_plugin.reap_capture import CHECK_ENV, OUTPUT_ENV, TABLE_ENV

GEOMETRY = ServingGeometry(tensor_parallel_size=1, data_parallel_size=16, pipeline_parallel_size=1, gpus_per_task=4)
STEP_TOKENS = 16_640
"""A step holds the longest calibration prompt, so no prompt is split between steps."""
FLUSH_PROMPT = np.arange(1000, 1032, dtype=np.int32)
PLUGIN = Path(__file__).with_name("vllm_plugin")


def write_table(rows: list[dict], path: Path) -> None:
    """The plugin's view of the prompts: joined tokens and masks, offsets, sampled positions, flush marker last."""
    tokens = [np.asarray(row["input_ids"], np.int32) for row in rows] + [FLUSH_PROMPT]
    trained = [np.asarray(row["trained"], bool) for row in rows] + [np.zeros(len(FLUSH_PROMPT), bool)]
    sampled = [np.asarray(row["sampled"], np.int32) for row in rows] + [np.full(SAMPLES_PER_PROMPT, -1, np.int32)]
    np.savez(
        path,
        tokens=np.concatenate(tokens),
        trained=np.concatenate(trained),
        offsets=np.concatenate([[0], np.cumsum([len(item) for item in tokens])]),
        sampled=np.stack(sampled),
    )


def send_prompts(server: Server, rows: list[dict]) -> None:
    ranks = GEOMETRY.data_parallel_size
    ordered = sorted(rows, key=lambda row: len(row["input_ids"]), reverse=True)

    def feed(rank: int) -> int:
        for row in ordered[rank::ranks]:
            server.complete(row["input_ids"], max_tokens=1, headers={"X-data-parallel-rank": str(rank)})
        return sum(len(row["input_ids"]) for row in ordered[rank::ranks])

    def flush(rank: int) -> None:
        server.complete(FLUSH_PROMPT.tolist(), max_tokens=1, headers={"X-data-parallel-rank": str(rank)})

    with concurrent.futures.ThreadPoolExecutor(ranks) as pool:
        started = time.monotonic()
        tokens = sum(pool.map(feed, range(ranks)))
        seconds = time.monotonic() - started
        list(pool.map(flush, range(ranks)))
    result(f"captured {len(rows)} prompts, {tokens} tokens in {seconds:.0f} s, {tokens / seconds:.0f} tok/s")


def main() -> None:
    configure_logging(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", required=True, help="calibration.parquet")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=None, help="Use only the first prompts.")
    parser.add_argument("--check", action="store_true", help="Also keep the experts' combined output.")
    args = parser.parse_args()
    configure_coreweave_s3()
    log_host_memory()
    with StoragePath(args.calibration).open("rb") as stream:
        rows = pq.read_table(stream, columns=["input_ids", "trained", "sampled"]).slice(0, args.limit).to_pylist()

    with tempfile.TemporaryDirectory(prefix="reap-capture-") as scratch:
        table, records = Path(scratch) / "table.npz", Path(scratch) / "records"
        records.mkdir()
        write_table(rows, table)
        environment = {
            "PYTHONPATH": os.pathsep.join(filter(None, (str(PLUGIN), os.environ.get("PYTHONPATH")))),
            TABLE_ENV: str(table),
            OUTPUT_ENV: str(records),
            "VLLM_USE_NCCL_SYMM_MEM": "1",
            "MAX_JOBS": "64",
            "RUNAI_STREAMER_MEMORY_LIMIT": str(16 << 30),
            **({CHECK_ENV: "1"} if args.check else {}),
        }
        serve_args = [
            "--enable-expert-parallel", "--gpu-memory-utilization", "0.85", "--max-num-seqs", "8",
            "--max-model-len", str(STEP_TOKENS), "--no-enable-prefix-caching", "--model-loader-extra-config",
            json.dumps({"distributed": True, "concurrency": 4, "memory_limit": 16 << 30}),
        ]  # fmt: skip
        with gang_server(
            GEOMETRY,
            "capture",
            MOCHI_STEP_400407_EXPORT,
            serve_args,
            startup_seconds=3600,
            environment=environment,
            splitting_ops=["vllm::reap_tap_input", *(["vllm::reap_tap_output"] if args.check else [])],
            max_num_batched_tokens=STEP_TOKENS,
        ) as server:
            if server is not None:
                send_prompts(server, rows)
        files = sorted(records.glob("*.safetensors"))
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda file: StoragePath(prefix_join(args.output, file.name)).upload_from(str(file)), files))
        result(f"uploaded {len(files)} files, {sum(file.stat().st_size for file in files) / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
