# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Predict 16K gain from the benefit B of the real prefix and distractor cost D.

With r(t) = sqrt(T / (T + t)), fit B(t) = B(0) + b (1 - r(t)) and
D(t) = A_mix + (D(0) - A_mix) r(t). The three small widths share T and b.
The mix changes only the cost plateau. Gain G = B - D inherits the parent's
benefit level. At step 32 restart from measured B and D, adding b (r(32) - r(t))
to B and multiplying the remaining cost gap by r(t) / r(32).

Use the Marin prefix-swap panel for --corpus. Only 'report' reads outcomes.
Intervals resample donor blocks and omit training and model uncertainty.
"""

import argparse
import gzip
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import NATURAL, RESAMPLES, SEED, Estimate, _estimate
from .corpus import Example
from .prefix_swap import CONDITIONS, _bits, blocks
from .scaling import SMALL, TAUS, UPDATES, WEIGHTS, parent_file, pilot_files

TARGETS = ("d1536", "d2048")


@dataclass(frozen=True)
class Curve:
    tau: np.ndarray
    increment: np.ndarray
    plateau: np.ndarray


@dataclass(frozen=True)
class Forecast:
    size: str
    weight: int
    start: int
    steps: int
    prediction: dict[str, Estimate]
    measured: dict[str, float] | None
    error: dict[str, Estimate] | None
    carry_error: dict[str, Estimate] | None


def fit_curve(parent: np.ndarray, observed: np.ndarray) -> Curve:
    """Fit B,D jointly per draw. Axes are draw, width, [mix, update], component."""
    draws, widths, _ = parent.shape
    if parent.shape[2] != 2 or observed.shape != (draws, widths, len(WEIGHTS), len(UPDATES), 2):
        raise ValueError("Expected paired B,D for each width, mix and update")
    result = Curve(np.empty(draws), np.empty(draws), np.empty((draws, len(WEIGHTS))))
    best = np.full(draws, np.inf)
    change = observed[..., 0] - parent[:, :, None, None, 0]
    for tau in TAUS:
        r = np.sqrt(tau / (tau + np.array(UPDATES)))
        progress = 1 - r
        # At fixed T, project the B increments and each mix's D residuals onto progress.
        norm = widths * np.sum(progress**2)
        b = np.sum(change * progress, axis=(1, 2, 3)) / (len(WEIGHTS) * norm)
        residual = observed[..., 1] - parent[:, :, None, None, 1] * r
        a = np.sum(residual * progress, axis=(1, 3)) / norm
        error_b = change - b[:, None, None, None] * progress
        error_d = residual - a[:, None, :, None] * progress
        loss = np.sum(error_b**2 + error_d**2, axis=(1, 2, 3))
        better = loss < best
        result.tau[better], result.increment[better], result.plateau[better] = tau, b[better], a[better]
        best[better] = loss[better]
    return result


def predict(curve: Curve, initial: np.ndarray, weight: int, start: int, step: int) -> np.ndarray:
    """Advance each paired B,D observation from start to step."""
    r_start = np.sqrt(curve.tau / (curve.tau + start))
    r_step = np.sqrt(curve.tau / (curve.tau + step))
    limit = curve.plateau[:, WEIGHTS.index(weight)]
    benefit = initial[:, 0] + curve.increment * (r_start - r_step)
    cost = limit + (initial[:, 1] - limit) * r_step / r_start
    return np.column_stack((benefit, cost))


def _draws(corpus: Path, pairs: list[tuple[Path, Path]]) -> np.ndarray:
    """Pool bytes in each source, resampling whole exchange blocks jointly across runs."""
    with gzip.open(corpus, "rb") as stream:
        raw = stream.read()
    digest = hashlib.sha256(raw).hexdigest()
    examples = [Example(**json.loads(line)) for line in raw.splitlines()]
    groups = list(blocks(examples))
    scores = [_bits(examples, digest, *pair) for pair in pairs]
    domains = []
    for index, source in enumerate(NATURAL):
        units = [group for group in groups if group[0].source == source]
        n = len(units)
        if not n:
            raise ValueError(f"Missing donor blocks for {source}")
        rng = np.random.default_rng([SEED, index])
        counts = np.ones((RESAMPLES + 1, n))
        counts[1:] = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES)
        lengths = np.array([sum(len(ex.target.encode()) for ex in group) for group in units])[:, None]
        totals = np.array(
            [[sum(file[source, ex.uid, c] for ex in group) for file in scores for c in CONDITIONS] for group in units]
        )
        domains.append(((counts @ totals) / (counts @ lengths)).reshape(len(counts), len(scores), 3))
    short, full, swap = np.moveaxis(np.mean(domains, axis=0), -1, 0)
    return np.stack((swap - full, swap - short), axis=-1)


def _pilots(root: Path, size: str, weight: int, updates: tuple[int, ...]) -> list[tuple[Path, Path]]:
    paths = pilot_files(root, size, weight, updates)
    return [(path, path.with_name(path.name.replace("-p16-", "-s16-"))) for path in paths]


def _metrics(values: np.ndarray, parent: np.ndarray) -> dict[str, np.ndarray]:
    benefit, cost = values.T
    gain = benefit - cost
    return dict(benefit=benefit, distractor_cost=cost, gain=gain, delta_gain=gain - (parent[:, 0] - parent[:, 1]))


def forecast(
    root: Path,
    corpus: Path,
    target: str,
    weight: int,
    *,
    calibrated: bool = False,
    verify: bool = False,
    updates: tuple[int, ...] | None = None,
) -> tuple[Curve, list[Forecast]]:
    """Use only the requested target measurements. Error is prediction minus measured value."""
    start = 32 if calibrated else 0
    if updates is None:
        updates = (128, 256) if verify or calibrated else UPDATES
    if target not in TARGETS or weight not in WEIGHTS:
        raise ValueError("Expected a held-out width and known mix")
    if not updates or any(t not in UPDATES or t <= start for t in updates):
        raise ValueError("Expected updates after the calibration point")
    pairs = [(parent_file(root, s), root / f"cg169-s16-{s}-4q148-a.jsonl") for s in (*SMALL, target)]
    for size in SMALL:
        for mix in WEIGHTS:
            pairs.extend(_pilots(root, size, mix, UPDATES))
    end = len(pairs)
    requested = ((32,) if calibrated else ()) + (updates if verify else ())
    if requested:
        pairs.extend(_pilots(root, target, weight, requested))
    values = _draws(corpus, pairs)
    n = len(SMALL)
    grid = values[:, n + 1 : end].reshape(len(values), n, len(WEIGHTS), len(UPDATES), 2)
    curve = fit_curve(values[:, :n], grid)
    parent = values[:, n]
    initial = values[:, end] if calibrated else parent
    carry = _metrics(initial, parent)
    forecasts = []
    for step in updates:
        y = _metrics(predict(curve, initial, weight, start, step), parent)
        measured = error = carry_error = None
        if verify:
            actual = _metrics(values[:, end + requested.index(step)], parent)
            measured = {k: float(x[0]) for k, x in actual.items()}
            error = {k: _estimate(y[k] - x) for k, x in actual.items()}
            carry_error = {k: _estimate(carry[k] - x) for k, x in actual.items()}
        prediction = {k: _estimate(x) for k, x in y.items()}
        forecasts.append(Forecast(target, weight, start, step, prediction, measured, error, carry_error))
    return curve, forecasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("forecast", "report"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--weight", type=int, choices=WEIGHTS, required=True)
    parser.add_argument("--calibrated", action="store_true", help="Use the target's step-32 scores")
    parser.add_argument("--updates", type=int, nargs="+", choices=UPDATES)
    args = parser.parse_args()
    curve, rows = forecast(
        args.root,
        args.corpus,
        args.target,
        args.weight,
        calibrated=args.calibrated,
        verify=args.mode == "report",
        updates=tuple(args.updates) if args.updates else None,
    )
    params = dict(
        tau=asdict(_estimate(curve.tau)),
        increment=asdict(_estimate(curve.increment)),
        plateau={m: asdict(_estimate(curve.plateau[:, i])) for i, m in enumerate(WEIGHTS)},
    )
    print(json.dumps(params, allow_nan=False))
    for row in rows:
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
