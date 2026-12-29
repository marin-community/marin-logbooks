# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write a Mochi checkpoint that keeps the best-scored experts of every layer.

Kept experts are renumbered in their original order. The router's weight and bias keep the matching rows,
``num_experts`` changes in the config, and every other tensor is copied. ``reap_manifest.json`` records
the kept experts and the full ranking, so another ratio needs no new capture.
"""

import argparse
import concurrent.futures
import hashlib
import io
import json
import logging
import multiprocessing
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.filesystem.transfer import copy as copy_storage_file
from rigging.log_setup import configure_logging
from safetensors import safe_open
from safetensors.torch import save_file

from experiments.reap.server import result

logger = logging.getLogger(__name__)

EXPERT = re.compile(r"(model\.layers\.(\d+)\.mlp\.experts\.)(\d+)(\..+)")
ROUTER = re.compile(r"model\.layers\.(\d+)\.mlp\.router\.(?:weight|bias)")
INDEX, CONFIG = "model.safetensors.index.json", "config.json"


CRITERIA = {
    "mean": "mean over choosing tokens of combine weight x expert output norm after latent_up_proj (REAP)",
    "total": "sum over choosing tokens of combine weight x expert output norm after latent_up_proj",
}


def expert_scores(sums: np.ndarray, criterion: str = "mean") -> np.ndarray:
    """Scores ``(layers, experts)`` after the up projection; an expert no sampled token chose scores 0."""
    tokens, score = sums[..., 0], sums[..., 2]
    axes = tuple(range(2, tokens.ndim))
    total = score.sum(axes)
    return total if criterion == "total" else total / np.maximum(tokens.sum(axes), 1)


def kept_experts(scores: np.ndarray, keep: int) -> list[list[int]]:
    """Per layer, the ``keep`` best experts in ascending order; ties go to the lower index."""
    return [sorted(np.argsort(-layer, kind="stable")[:keep].tolist()) for layer in scores]


def prune_tensors(names: list[str], read, kept: list[list[int]]) -> dict[str, torch.Tensor]:
    """The tensors of one shard under their new names, without the dropped experts."""
    places = [{expert: place for place, expert in enumerate(layer)} for layer in kept]
    output = {}
    for name in names:
        if match := EXPERT.fullmatch(name):
            place = places[int(match[2])].get(int(match[3]))
            if place is not None:
                output[f"{match[1]}{place}{match[4]}"] = read(name)
        elif match := ROUTER.fullmatch(name):
            output[name] = read(name)[kept[int(match[1])]].contiguous().clone()
        else:
            output[name] = read(name)
    return output


def digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def prune_shard(job: tuple[str, str, str, list[list[int]]]) -> tuple[str, dict[str, str], int]:
    """Prune one shard, then read the upload back and compare each tensor with its source."""
    source, destination, shard, kept = job
    configure_coreweave_s3()
    with tempfile.TemporaryDirectory(prefix="reap-prune-") as scratch:
        original, pruned, copy = (Path(scratch) / name for name in ("original", "pruned", "copy"))
        copy_storage_file(prefix_join(source, shard), str(original))
        with safe_open(original, "pt") as tensors:
            output = prune_tensors(list(tensors.keys()), tensors.get_tensor, kept)
        if not output:
            return shard, {}, 0
        save_file(output, pruned, metadata={"format": "pt"})
        original.unlink()
        copy_storage_file(str(pruned), prefix_join(destination, shard))
        expected = {name: digest(tensor) for name, tensor in output.items()}
        size = sum(tensor.numel() * tensor.element_size() for tensor in output.values())
        copy_storage_file(prefix_join(destination, shard), str(copy))
        with safe_open(copy, "pt") as tensors:
            found = {name: digest(tensors.get_tensor(name)) for name in tensors.keys()}
        if found != expected:
            raise RuntimeError(f"{shard} changed on upload")
    return shard, expected, size


def read_json(url: str) -> dict:
    return json.loads(StoragePath(url).read_bytes())


def main() -> None:
    configure_logging(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--scores", required=True, help="Directory of layer-*.npz files.")
    parser.add_argument("--keep", type=int, required=True)
    parser.add_argument("--criterion", choices=list(CRITERIA), required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    configure_coreweave_s3()
    config, index = read_json(prefix_join(args.source, CONFIG)), read_json(prefix_join(args.source, INDEX))
    layers = config["num_hidden_layers"]
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        urls = [prefix_join(args.scores, f"layer-{layer:02d}.npz") for layer in range(layers)]
        sums = np.stack(
            [np.load(io.BytesIO(data))["sums"] for data in pool.map(lambda u: StoragePath(u).read_bytes(), urls)]
        )
    scores = expert_scores(sums, args.criterion)
    kept = kept_experts(scores, args.keep)
    shards = sorted(set(index["weight_map"].values()))
    jobs = [(args.source, args.destination, shard, kept) for shard in shards]
    weight_map, hashes, total = {}, {}, 0
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
        for shard, digests, size in pool.map(prune_shard, jobs):
            weight_map |= dict.fromkeys(digests, shard)
            hashes |= digests
            total += size
    per_layer = defaultdict(set)
    for name in weight_map:
        if match := EXPERT.fullmatch(name):
            per_layer[int(match[2])].add(int(match[3]))
    if [per_layer[layer] for layer in range(layers)] != [set(range(args.keep))] * layers:
        raise RuntimeError("the pruned checkpoint does not have the expected experts in every layer")
    source_files = [path.name for path in StoragePath(args.source).ls()]
    for name in source_files:
        # The source's manifests hold hashes of the unpruned tensors, so they stay behind.
        if name.startswith(("tokenizer", "chat_template", "generation_config")):
            copy_storage_file(prefix_join(args.source, name), prefix_join(args.destination, name))
    manifest = {
        "source": args.source,
        "scores": args.scores,
        "criterion": CRITERIA[args.criterion],
        "num_experts_source": config["num_experts"],
        "num_experts": args.keep,
        "kept": kept,
        "ranking": [np.argsort(-layer, kind="stable").tolist() for layer in scores],
        "sha256": hashes,
    }
    write = lambda name, value: StoragePath(prefix_join(args.destination, name)).write_text(json.dumps(value))  # noqa: E731
    write("reap_manifest.json", manifest)
    write(CONFIG, {**config, "num_experts": args.keep})
    # The index goes last, so a checkpoint without one is incomplete.
    write(INDEX, {"metadata": {"total_size": total}, "weight_map": weight_map})
    result(f"PRUNE DONE keep={args.keep} criterion={args.criterion} tensors={len(weight_map)} bytes={total}")


if __name__ == "__main__":
    main()
