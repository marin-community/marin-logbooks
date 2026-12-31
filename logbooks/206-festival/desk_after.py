# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate the exported desk policy and verify paired outcomes on the trusted host."""

import argparse
import asyncio
import json
import logging
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from marin.inference.config import ServedModelConfig
from marin.inference.serve import local_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.festival.browser import ATOMIC_DIGEST, FRESH_DIGEST, desk_catalog
from experiments.post_training.office.desk_eval import CHIPS, CONTEXT, SERVER, run_panel
from experiments.post_training.office.desk_replay import replay

BASELINE = "c7b25df1e1628f1a3e8904f41b976dd3721e5472461aba2a43e660f53020818d"
TRAIN = "99708c5c8e5c0bea68d6277d45d5d314b58e040cea6d72fa6fb39658500deca7"
HELD = "3d250cf93b8ee8bbc9db6a4e48795ce427ccc4919065140869aeaca3a8b66c7e"


def evaluate(archive: StoragePath, weights: StoragePath, output: StoragePath):
    configure_coreweave_s3()
    if output.exists():
        raise FileExistsError(output)
    index = (weights / "model.safetensors.index.json").read_bytes()
    with TemporaryDirectory() as folder:
        path = Path(folder) / "tasks.parquet"
        path.write_bytes(archive.read_bytes())
        tasks = list(desk_catalog(path, ATOMIC_DIGEST).values())
    config = ServedModelConfig(weights=str(weights), api_model="snowball", tensor_parallel_size=1, max_model_len=CONTEXT)
    with local_inference(config, SERVER, num_chips=CHIPS) as session:
        run_panel(tasks, session.model.endpoint, ATOMIC_DIGEST, output, str(weights), sha256(index).hexdigest())


def identifiers(path: Path, digest: str) -> set[str]:
    assert sha256(path.read_bytes()).hexdigest() == digest
    return {json.loads(row)["id"] for row in pq.read_table(path)["task_spec"].to_pylist()}


async def compare(root: Path, output: Path):
    """Check every observation, including baseline calls scored under the stricter contract."""
    frozen = root / "fresh-v025.json"
    assert sha256(frozen.read_bytes()).hexdigest() == BASELINE
    before = json.loads(frozen.read_text())
    after = json.loads(output.read_text())
    original = desk_catalog(root / "desk-fresh-v1.parquet", FRESH_DIGEST)
    atomic = desk_catalog(root / "desk-fresh-atomic-v1.parquet", ATOMIC_DIGEST)
    assert before["archive"] == FRESH_DIGEST and after["archive"] == ATOMIC_DIGEST
    assert all(before[k] == after[k] for k in ("sampling", "context", "completion", "limits"))
    train = identifiers(root / "desk-rl/train.parquet", TRAIN)
    held = identifiers(root / "desk-rl/held.parquet", HELD)
    assert train.isdisjoint(held) and train | held == set(atomic)
    ops = json.loads((root / "desk-rl/operations.json").read_text())
    assert {ops[key] for key in train}.isdisjoint({ops[key] for key in held})
    pairs = {"train": Counter(), "held": Counter()}
    deltas = {"train": Counter(), "held": Counter()}
    for key, old, new in zip(original, before["rows"], after["rows"], strict=True):
        task = atomic[key]
        assert old["id"] == new["id"] == key
        assert original[key].context == task.context and original[key].interaction_tools == task.interaction_tools
        assert await replay(original[key], old) == old
        regraded = await replay(task, old)
        assert dict(old, digest=new["digest"]) == regraded and await replay(task, new) == new
        name = "train" if key in train else "held"
        pairs[name][int(old["reward"]), int(new["reward"])] += 1
        deltas[name][ops[key]] += int(new["reward"] - old["reward"])
    for group, counts in pairs.items():
        print(
            group,
            counts.total(),
            "before",
            counts[1, 1] + counts[1, 0],
            "after",
            counts[1, 1] + counts[0, 1],
            "gains",
            counts[0, 1],
            "losses",
            counts[1, 0],
            "family net changes",
            Counter(deltas[group].values()),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score")
    for field in ("archive", "weights", "output"):
        score.add_argument(field, type=StoragePath)
    pair = commands.add_parser("compare")
    pair.add_argument("root", type=Path)
    pair.add_argument("output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.command == "score":
        evaluate(args.archive, args.weights, args.output)
    else:
        asyncio.run(compare(args.root, args.output))
