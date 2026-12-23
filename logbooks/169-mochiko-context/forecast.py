# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit extension gain from at least three rungs and test it on a larger rung."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import NATURAL, RESAMPLES, SEED, Estimate, _draws, _estimate, read_scores, summarize

# Active non-embedding counts (millions) from the published ladder schedule.
ACTIVE = {"d512": 20.84, "d768": 60.56, "d1024": 162.00, "d1536": 481.30, "d2048": 1170.74}


@dataclass(frozen=True)
class Prediction:
    domain: str
    metric: str
    target: str
    observed_small: list[float]
    forecast: Estimate
    carry_forward: float
    backtest_error: float
    actual: float | None
    error: Estimate | None


def linear_weights(sizes: list[str], target: str) -> np.ndarray:
    """OLS extrapolation on log active parameters. Compute the same projection for every bootstrap draw."""
    x = np.log([ACTIVE[s] for s in sizes])
    dx = x - x.mean()
    return 1 / len(x) + dx * ((np.log(ACTIVE[target]) - x.mean()) / (dx @ dx))


def forecast(domain: str, metric: str, values: np.ndarray, sizes: list[str], target: str) -> Prediction:
    n = len(sizes)
    fit = values[:, :n] @ linear_weights(sizes, target)
    previous = values[0, : n - 1] @ linear_weights(sizes[:-1], sizes[-1])
    backtest = previous - values[0, n - 1]
    observed = values[:, n] if values.shape[1] == n + 1 else None
    return Prediction(
        domain=domain,
        metric=metric,
        target=target,
        observed_small=values[0, :n].tolist(),
        forecast=_estimate(fit),
        carry_forward=float(values[0, n - 1]),
        backtest_error=float(backtest),
        actual=float(observed[0]) if observed is not None else None,
        error=_estimate(fit - observed) if observed is not None else None,
    )


def fit(
    corpus: Path,
    pairs: list[tuple[Path, Path]],
    target: str,
    *,
    verify: bool = False,
    sources: tuple[str, ...] = (*NATURAL, "lookup", "mrcr"),
) -> list[Prediction]:
    """Use the same bootstrap resamples for all checkpoints and both conditioning lengths."""
    sizes = []
    files = []
    stages = set()
    for before, after in pairs:
        with before.open() as left, after.open() as right:
            pre, post = json.loads(next(left)), json.loads(next(right))
        if pre["size"] != post["size"] or post["checkpoint"] == pre["checkpoint"]:
            raise ValueError("Need distinct checkpoints of one width")
        sizes.append(pre["size"])
        stages.add((pre["stage"], post["stage"], pre["qk"], post["qk"]))
        summarize(before, after, corpus=corpus, sources=sources, conditions=["4k"], resamples=10)
        files.extend([read_scores(before), read_scores(after)])
    if len(stages) != 1 or (verify and sizes.pop() != target):
        raise ValueError("Mixed stages, QK settings or invalid verification rung")
    if len(sizes) < 3 or any(ACTIVE[x] >= ACTIVE[y] for x, y in zip(sizes, [*sizes[1:], target], strict=True)):
        raise ValueError("Use three or more increasing rungs below the forecast target")

    samples = {}
    for source in sources:
        rows = [row for key, row in sorted(files[0].items()) if key[0] == source and key[2] == "4k"]
        draws = _draws(rows, files, RESAMPLES, SEED)["micro"]
        samples[source] = draws.reshape(len(draws), len(pairs), 2, 2)
    if set(NATURAL) <= set(samples):
        samples["natural"] = np.mean([samples[k] for k in NATURAL], axis=0)
    result = []
    for domain, values in samples.items():
        gain = values[:, :, :, 0] - values[:, :, :, 1]
        for metric, y in [
            ("delta_gain", gain[:, :, 1] - gain[:, :, 0]),
            ("gain", gain[:, :, 1]),
            ("full_improvement", values[:, :, 0, 1] - values[:, :, 1, 1]),
            ("short_improvement", values[:, :, 0, 0] - values[:, :, 1, 0]),
        ]:
            result.append(forecast(domain, metric, y, sizes, target))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--pair", type=Path, nargs=2, action="append", required=True)
    parser.add_argument("--target", required=True, choices=ACTIVE)
    parser.add_argument("--sources", nargs="+", default=[*NATURAL, "lookup", "mrcr"])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for row in fit(args.corpus, args.pair, args.target, verify=args.verify, sources=tuple(args.sources)):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
