# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Choose the cheapest 65K budget predicted to stay close to the 512-update run.

    uv run python -m logbooks.169-mochiko-context.budget_decision \
        --corpus PANEL --root SCORES choose d2048
    uv run python -m logbooks.169-mochiko-context.budget_decision \
        --corpus PANEL --root SCORES replay

All three one-sided gaps must be below or equal to the tolerance. They are
extra 4K BPB, extra full BPB and missing context gain. Select at 128 or 256
using the recipient through that update and the nearest smaller complete trajectory.
Recompute the choice on each paired document draw. Hold stops immediately. Fixed
256 ignores the forecast. The oracle sees the actual recipient through 512.

Saved fractions count only recipient 65K updates, including the pilot.
They exclude the cost of the completed donor and all evaluation. Cases carry
equal weight, so this is an average fraction per run, independent of width.
Intervals describe sensitivity to the evaluation panel at fixed trajectories.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .forecast_bands import DESIGNS, METRICS, Curve, _predict, _widths, paired_curves

BUDGETS = (128, 256, 512)
TOLERANCE = 0.0005
# Positive gaps mean that stopping early was worse.
SIGNS = np.array([1, 1, -1])


@dataclass(frozen=True)
class Choice:
    width: str
    arm: str
    donor: str
    method: str
    updates: int
    selection_fraction: dict[int, float]
    forecast_gaps: dict[str, float] | None
    measured_gaps: dict[str, float] | None
    met_target: bool | None


@dataclass(frozen=True)
class Performance:
    fraction_saved: Estimate
    fraction_missing_target: Estimate
    mean_excess_bpb: Estimate


@dataclass(frozen=True)
class Report:
    origin: int
    tolerance: float
    choices: list[Choice]
    performance: dict[str, Performance]


def _gaps(values: np.ndarray) -> np.ndarray:
    """Compare each candidate with the final budget within draw and arm."""
    return (values - values[..., -1:, :]) * SIGNS


def _select(gaps: np.ndarray, tolerance: float) -> np.ndarray:
    if not np.isfinite(gaps).all():
        raise ValueError("Nonfinite forecast or observation")
    eligible = np.max(gaps, axis=-1) <= tolerance
    return np.argmax(eligible, axis=-1)


def _at(gaps: np.ndarray, decisions: np.ndarray) -> np.ndarray:
    return np.take_along_axis(gaps, decisions[..., None, None], axis=-2)[..., 0, :]


def _predictions(prefix: Curve, donor: Curve) -> dict[str, np.ndarray]:
    origin = max(prefix)
    forecasts = [_predict(prefix, donor, origin, t) for t in BUDGETS if t > origin]
    return {key: _gaps(np.stack([prefix[origin], *(f[key] for f in forecasts)], axis=-2)) for key in forecasts[0]}


def _row(gaps: np.ndarray | None, column: int) -> dict[str, float] | None:
    return None if gaps is None else dict(zip(METRICS, gaps[0, column].tolist(), strict=True))


def evaluate(
    root: Path,
    corpus: Path,
    *,
    design: str = "pair",
    recipient: str | None = None,
    tolerance: float = TOLERANCE,
    origin: int = BUDGETS[0],
) -> Report:
    """Replay on complete pairs or seal a named recipient at the decision point."""
    if origin not in BUDGETS[:-1]:
        raise ValueError("Decision must precede the final budget and have a measured prefix")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected finite nonnegative BPB tolerance")
    arms = DESIGNS[design]
    # d512 stops before the donor horizon. d768 can only serve as a donor.
    pairs = [(a, b) for a, b in pairwise(_widths(design)[1:]) if recipient is None or b == recipient]
    if not pairs:
        raise ValueError("A decision requires an earlier width with the same arms through 512")
    budgets = BUDGETS[BUDGETS.index(origin) :]
    end = budgets[-1]
    limits = {donor: end for donor, _ in pairs} | {size: origin if recipient else end for _, size in pairs}
    curves = paired_curves(root, corpus, limits, arms)
    rows = []
    scores: dict[str, list[np.ndarray]] = {}
    for donor, width in pairs:
        run = curves[width]
        prefix = {step: data for step, data in run.items() if step <= origin}
        predictions = _predictions(prefix, curves[donor])
        choices = {key: _select(gaps, tolerance) for key, gaps in predictions.items()}
        actual = None
        if recipient is None:
            actual = _gaps(np.stack([run[t] for t in budgets], axis=-2))
            oracle = _select(actual, tolerance)
            choices.update({f"fixed_{t}": np.full_like(oracle, budgets.index(t)) for t in BUDGETS[1:]})
            choices["oracle"] = oracle

        for key, indices in choices.items():
            updates = np.array(budgets)[indices]
            forecast = _at(predictions[key], indices) if key in predictions else None
            measured = missed = None
            if actual is not None:
                measured = _at(actual, indices)
                worst = np.max(measured, axis=-1)
                missed = worst > tolerance
                scores.setdefault(key, []).append(
                    np.stack([1 - updates / end, missed, np.maximum(worst - tolerance, 0.0)], axis=-1)
                )
            for i, arm in enumerate(arms):
                rows.append(
                    Choice(
                        width,
                        arm,
                        donor,
                        key,
                        int(updates[0, i]),
                        {b: float(np.mean(updates[1:, i] == b)) for b in budgets},
                        _row(forecast, i),
                        _row(measured, i),
                        None if missed is None else not bool(missed[0, i]),
                    )
                )
    performance = {}
    for key, results in scores.items():
        mean = np.concatenate(results, axis=1).mean(axis=1)
        performance[key] = Performance(*[_estimate(metric) for metric in mean.T])
    return Report(origin, tolerance, rows, performance)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--design", choices=DESIGNS, default="pair")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    parser.add_argument("--origin", type=int, choices=BUDGETS[:-1], default=BUDGETS[0])
    commands = parser.add_subparsers(required=True)
    commands.add_parser("choose").add_argument("recipient")
    commands.add_parser("replay")
    print(json.dumps(asdict(evaluate(**vars(parser.parse_args()))), allow_nan=False))


if __name__ == "__main__":
    main()
