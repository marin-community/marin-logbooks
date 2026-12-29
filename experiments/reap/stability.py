# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decide whether the expert scores are stable enough to prune from.

The limits were fixed before the full scores existed: 99% of layer-expert pairs have 256 samples, and the
two halves of the prompts, scored apart, keep the same experts to 95% on average and 90% in every layer.
"""

import argparse
import io
import json

import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.reap.mix import MIX
from experiments.reap.prune import CRITERIA, expert_scores, kept_experts
from experiments.reap.server import result

MIN_SAMPLES, MIN_COVERED = 256, 0.99
MIN_MEAN_OVERLAP, MIN_LAYER_OVERLAP = 0.95, 0.90


def overlap(first: np.ndarray, second: np.ndarray, keep: int) -> np.ndarray:
    """Per layer, the share of ``keep`` experts that both score tables keep."""
    pairs = zip(kept_experts(first, keep), kept_experts(second, keep), strict=True)
    return np.array([len(set(a) & set(b)) / keep for a, b in pairs])


def stability(sums: np.ndarray, counts: np.ndarray, keeps: list[int], criterion: str = "mean") -> dict:
    """``sums`` is ``(layers, experts, categories, halves, trained, 3)``; ``counts`` lacks the last axis."""
    samples = sums[..., 0].sum((2, 3, 4))
    scores = expert_scores(sums, criterion)
    report = {
        "covered": float((samples >= MIN_SAMPLES).mean()),
        "fewest_samples": int(samples.min()),
        "keeps": {},
    }
    routed = counts.sum((2, 3, 4))
    for keep in keeps:
        halves = overlap(*(expert_scores(sums[:, :, :, half], criterion) for half in range(2)), keep)
        kept = np.zeros_like(routed, dtype=bool)
        for layer, experts in enumerate(kept_experts(scores, keep)):
            kept[layer, experts] = True
        report["keeps"][keep] = {
            "half_overlap_mean": float(halves.mean()),
            "half_overlap_worst_layer": float(halves.min()),
            "choices_kept": float((routed * kept).sum() / routed.sum()),
            "overlap_with_one_category": {
                name: float(overlap(scores, expert_scores(sums[:, :, [index]], criterion), keep).mean())
                for index, name in enumerate(MIX)
            },
        }
    report["passes"] = report["covered"] >= MIN_COVERED and all(
        row["half_overlap_mean"] >= MIN_MEAN_OVERLAP and row["half_overlap_worst_layer"] >= MIN_LAYER_OVERLAP
        for row in report["keeps"].values()
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--layers", type=int, default=48)
    parser.add_argument("--keep", type=int, nargs="+", default=[288, 192])
    args = parser.parse_args()
    configure_coreweave_s3()
    urls = [prefix_join(args.scores, f"layer-{layer:02d}.npz") for layer in range(args.layers)]
    tables = [np.load(io.BytesIO(StoragePath(url).read_bytes())) for url in urls]
    sums, counts = (np.stack([table[name] for table in tables]) for name in ("sums", "counts"))
    report = {criterion: stability(sums, counts, args.keep, criterion) for criterion in CRITERIA}
    StoragePath(prefix_join(args.scores, "stability.json")).write_text(json.dumps(report, indent=1))
    result(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
