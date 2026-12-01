# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure the real DCP writer on bounded synthetic state, without model inputs."""

import argparse
import json
import platform
import re
import resource
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from fsspec import AbstractFileSystem
from loguru import logger
from rigging.filesystem.buckets import filesystem_for
from skyrl_train.distributed.megatron.checkpoint_writer import StagedMasterWeightsWriter
from skyrl_train.io.checkpoint_reader import RecordCheckpointReader
from skyrl_train.io.torch_distributed_checkpoint import AbortableFsspecFileSystem
from torch.distributed.checkpoint import DefaultLoadPlanner, DefaultSavePlanner, load

MIB = 2**20
MAX_OUTPUT_BYTES = 64 * MIB
STAGING_BUDGET_BYTES = 4 * MIB
STAGING_MESSAGE = re.compile(r"Checkpoint staged (\d+) bytes on rank (\d+), peak (\d+) bytes")


def inventory(filesystem: AbstractFileSystem, path: str) -> dict[str, int]:
    return {
        name: int(item["size"]) for name, item in filesystem.find(path, detail=True).items() if item["type"] == "file"
    }


def measure(output: str) -> dict:
    """Write and restore two tiny checkpoints through the maintained writer."""
    filesystem, key = filesystem_for(output)
    if filesystem.exists(key):
        raise FileExistsError(f"Refuse to reuse a staging measurement prefix: {output}")
    staged = []

    def record(message):
        match = STAGING_MESSAGE.fullmatch(message.record["message"])
        if match:
            staged.append(dict(zip(("bytes", "rank", "peak_bytes"), map(int, match.groups()), strict=True)))

    sink = logger.add(record)
    baseline_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    measurements = []
    try:
        for step in (1, 2):
            # One 8MiB record exceeds the 4MiB budget and must be staged alone.
            # The BF16 model aliases its FP32 master; both restore paths are checked.
            master = torch.arange(2 * MIB, dtype=torch.float32)
            state = {
                "decoder.weight": master.bfloat16(),
                "optimizer.state.param.decoder.weight": master,
                "optimizer.state.exp_avg.decoder.weight": torch.ones_like(master),
                "rng": torch.arange(32, dtype=torch.uint8),
            }
            destination = key.rstrip("/") + f"/global_step_{step}/policy"
            writer = StagedMasterWeightsWriter(destination, filesystem=filesystem, max_staged_bytes=STAGING_BUDGET_BYTES)
            writer.save(dict(state), planner=DefaultSavePlanner(flatten_state_dict=False, flatten_sharded_tensors=False))
            restored = {name: torch.empty_like(tensor) for name, tensor in state.items()}
            reader = RecordCheckpointReader(destination)
            reader.fs = AbortableFsspecFileSystem(filesystem)
            reader.path = destination
            load(
                restored,
                storage_reader=reader,
                planner=DefaultLoadPlanner(flatten_state_dict=False, flatten_sharded_tensors=False),
                no_dist=True,
            )
            for name, expected in state.items():
                torch.testing.assert_close(restored[name], expected, rtol=0, atol=0)
            objects = inventory(filesystem, key)
            size = sum(objects.values())
            if size > MAX_OUTPUT_BYTES:
                raise RuntimeError(f"Bounded staging output exceeded64MiB: {size}")
            measurements.append({"step": step, "destination_bytes": size, "objects": len(objects)})
    finally:
        logger.remove(sink)
    if len(staged) != 2:
        raise RuntimeError(f"Expected two staging measurements, found {len(staged)}")
    rss_units = 1 if platform.system() == "Darwin" else 1024
    return {
        "scope": "bounded synthetic DCP serialization/restore; not full-model qualification",
        "output": output,
        "staging_budget_bytes": STAGING_BUDGET_BYTES,
        "staging": staged,
        "destination_inventory": measurements,
        "baseline_process_high_water_rss_bytes": baseline_rss * rss_units,
        "process_high_water_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_units,
        "local_weight_staging_bytes": 0,
        "roundtrip_exact": True,
        "full_model_transient_peak_measured": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, help="Fresh in-region synthetic-output prefix, or 'local' for CPU gate"
    )
    args = parser.parse_args()
    if args.output == "local":
        with TemporaryDirectory(prefix="mochi-sc-staging-") as directory:
            receipt = measure(str(Path(directory) / "checkpoints"))
    else:
        receipt = measure(args.output)
        filesystem, key = filesystem_for(args.output.rstrip("/") + "/receipt.json")
        with filesystem.open(key, "w") as stream:
            json.dump(receipt, stream, indent=2)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
