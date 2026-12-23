# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score normalized neural cache mixtures, sharing documents and windows with the native model."""

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from .analysis import RESAMPLES, SEED, Estimate, _check_corpus, _draws, _estimate, read_scores
from .suffix_cache import interpolate

GUARDS = (0, 16384)
TEMPERATURES = (8.0, 16.0, 32.0, 64.0, 128.0)
WEIGHTS = (1 / 1024, 1 / 256, 1 / 64, 1 / 16, 1 / 4)
CAPS = ("4k", "16k")
SOURCES = ("book", "code")


def cache_record(logps: np.ndarray, masses: np.ndarray, positions: np.ndarray) -> dict:
    """Reduce per-token probabilities to total bits by guard, temperature and mixture weight."""
    shape = (len(logps), len(GUARDS), len(TEMPERATURES))
    expected_empty = positions[:, None, None] <= np.array(GUARDS)[None, :, None]
    if masses.shape != shape or not (np.isnan(masses) == expected_empty).all():
        raise ValueError("Cache availability does not match visible keys")
    bits = np.broadcast_to(-logps.astype(np.float64)[:, None, None] / math.log(2), shape)
    mixed = interpolate(bits.ravel(), masses.astype(np.float64).ravel(), np.asarray(WEIGHTS))
    totals = mixed.reshape(len(WEIGHTS), *shape).sum(axis=1).transpose(1, 2, 0)
    return dict(guards=GUARDS, temperatures=TEMPERATURES, weights=WEIGHTS, bits=totals.tolist())


@dataclass(frozen=True)
class Result:
    guard: int
    temperature: float
    weight: float
    source: str
    short: Estimate
    middle: Estimate
    full: Estimate
    gain: Estimate
    gain16: Estimate


def compare(scores: Path, corpus: Path, sources: tuple[str, ...]) -> list[Result]:
    """Return paired changes in BPB and in context gain relative to the native forward pass."""
    base = read_scores(scores)
    _check_corpus(corpus, base, CAPS, sources, 0)
    grid = tuple(product(GUARDS, TEMPERATURES, WEIGHTS))
    mixtures = [{} for _ in grid]
    with scores.open() as rows:
        for line in rows:
            record = json.loads(line)
            key = record["source"], record["uid"], record["condition"]
            cache = record["continuous_cache"]
            bits = np.asarray(cache["bits"])
            axes = tuple(tuple(cache[name]) for name in ("guards", "temperatures", "weights"))
            if axes != (GUARDS, TEMPERATURES, WEIGHTS) or bits.shape != tuple(map(len, axes)):
                raise ValueError(f"Cache grid changed for {key}")
            if not np.isfinite(bits).all() or (bits < 0).any():
                raise ValueError(f"Invalid total for {key}")
            for model, value in zip(mixtures, bits.ravel(), strict=True):
                model[key] = replace(base[key], bits=value)
    deltas = {}
    for source in sources:
        samples = []
        for cap in CAPS:
            targets = [v for k, v in sorted(base.items()) if k[0] == source and k[2] == cap]
            paired = _draws(targets, [base, *mixtures], RESAMPLES, SEED)["micro"]
            losses = paired.reshape(len(paired), len(mixtures) + 1, 2)
            samples.append(losses[:, 1:] - losses[:, :1])
        deltas[source] = np.stack([samples[0][..., 0], samples[1][..., 0], samples[0][..., 1]], axis=-1)
    if set(SOURCES) <= set(sources):
        deltas["book_code"] = np.mean([deltas[s] for s in SOURCES], axis=0)
    results = []
    for source, samples in deltas.items():
        for i, (guard, temp, weight) in enumerate(grid):
            a, b, c = samples[:, i].T
            results.append(Result(guard, temp, weight, source, *(_estimate(arr) for arr in (a, b, c, a - c, b - c))))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", default=SOURCES)
    args = parser.parse_args()
    for result in compare(args.scores, args.corpus, tuple(args.sources)):
        print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
