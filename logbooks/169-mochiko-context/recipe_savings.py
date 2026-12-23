# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Replay half-budget decisions on the sixteen staged 65K trajectories.

    uv run python -m logbooks.169-mochiko-context.recipe_savings \
        --root scratch/scores --corpus /tmp/m169-eval65-v1.jsonl.gz \
        --tolerance 0.0005 0.001

Each target is the same recipe or 4x standard at 512 on the same width.
Positive penalties mean higher short or full BPB or lower G4. At 128, use
the observed 128 and forecast 256 and 512 by averaging inverse root and
the smaller run's increment. At 256, use the observed 128 and 256 and
extrapolate 512 on log updates from 64/128/256. Apply the same method to
the reference recipe, including its own donor. D1536 uses CP4 for growing
and CP1 for standard. D2048 has a shorter 16K parent.

Speedup counts recipient updates spent through the decision, excluding
donors and evaluation. The observed speedup is the hindsight opportunity.
No passing checkpoint gives null. By-256 counts any passing early save.
At-256 tests exactly that save. A false positive predicts a pass where
none exists under the corresponding definition. Selected early failures
also count a bad choice when another early checkpoint would pass.

Average byte-pooled book and code losses equally. Pass rates rerun the
decision on paired document draws, conditional on these training runs.
"""

import argparse
import json
import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .budget_decision import BUDGETS, SIGNS, TOLERANCE
from .budget_scorecard import ARMS
from .dose import extrapolate
from .forecast_bands import METRICS, Curve, _predict, paired_curves
from .triple_forecast import RUNS, SIZES

ORIGINS = {"blend_128": 128, "log_256": 256}
DONORS = {"d1024": "d768", "d1536": "d1024", "d2048": "d1536"}
type Grid = dict[tuple[str, str], np.ndarray]


@dataclass(frozen=True)
class Choice:
    updates: int | None
    speedup: float | None
    pass_256: bool
    pass_rate_256: float
    pass_rate_by_256: float


@dataclass(frozen=True)
class Prediction:
    choice: Choice
    selected_passed: bool | None
    penalties_256: dict[str, float]


@dataclass(frozen=True)
class Trial:
    width: str
    arm: str
    penalties_256: dict[str, Estimate]
    observed: Choice
    predictions: dict[str, Prediction]


@dataclass(frozen=True)
class Counts:
    predicted: int
    observed: int
    false_positives: int
    false_negatives: int
    predicted_rate: Estimate
    observed_rate: Estimate
    rate_difference: Estimate


@dataclass(frozen=True)
class Performance:
    trials: int
    at_256: Counts
    by_256: Counts
    selected_early_failures: int


@dataclass(frozen=True)
class Report:
    tolerance: float
    target: str
    trials: list[Trial]
    methods: dict[str, Performance]


def _grids(curves: dict[str, Curve]) -> tuple[Grid, dict[str, Grid]]:
    observed, blend, log = {}, {}, {}
    steps = [64, 128, 256]
    for size, curve in curves.items():
        for i, arm in enumerate(ARMS):
            y = {t: values[:, i] for t, values in curve.items()}
            observed[size, arm] = np.stack([y[t] for t in BUDGETS], axis=1)
            history = np.stack([y[t] for t in steps], axis=-1)
            late = extrapolate(steps, 512, history.reshape(-1, len(steps)))["log"].reshape(y[256].shape)
            log[size, arm] = np.stack([y[128], y[256], late], axis=1)
            if size not in DONORS:
                continue
            source = "d1024" if size == "d2048" and arm.endswith("g") else DONORS[size]
            donor = {t: curves[source][t][:, i] for t in BUDGETS}
            prefix = {t: row for t, row in y.items() if t <= 128}
            predictions = [_predict(prefix, donor, 128, t)["blend"] for t in (256, 512)]
            blend[size, arm] = np.stack([y[128], *predictions], axis=1)
    return observed, {"blend_128": blend, "log_256": log}


def _penalties(grid: Grid, target: str) -> Grid:
    return {
        (size, arm): (candidate - grid[size, arm if target == "same" else "4"][:, -1:]) * SIGNS
        for (size, arm), candidate in grid.items()
    }


def _choice(passes: np.ndarray, origin: int) -> Choice:
    # The cross-recipe target may be unreachable even with all 512 updates.
    updates = BUDGETS[int(passes[0].argmax())] if passes[0].any() else None
    speedup = BUDGETS[-1] / max(updates, origin) if updates is not None else None
    return Choice(
        updates,
        speedup,
        bool(passes[0, 1]),
        float(passes[1:, 1].mean()),
        float(passes[1:, :2].any(axis=1).mean()),
    )


def _counts(predicted: np.ndarray, actual: np.ndarray) -> Counts:
    p, y = predicted[0], actual[0]
    a, b = predicted.mean(axis=1), actual.mean(axis=1)
    return Counts(
        int(p.sum()),
        int(y.sum()),
        int((p & ~y).sum()),
        int((~p & y).sum()),
        _estimate(a),
        _estimate(b),
        _estimate(a - b),
    )


def _report(target: str, tolerance: float, measured: Grid, forecasts: dict[str, Grid]) -> Report:
    observed = {key: (gaps <= tolerance).all(axis=-1) for key, gaps in measured.items()}
    decisions = {key: {} for key in measured}
    methods = {}
    for method, grid in forecasts.items():
        predicted = np.stack([(gaps <= tolerance).all(axis=-1) for gaps in grid.values()], axis=1)
        actual = np.stack([observed[key] for key in grid], axis=1)
        failures = 0
        for i, (key, gaps) in enumerate(grid.items()):
            choice = _choice(predicted[:, i], ORIGINS[method])
            passed = None
            if choice.updates is not None:
                passed = bool(actual[0, i, BUDGETS.index(choice.updates)])
                failures += int(choice.updates <= 256 and not passed)
            penalties = dict(zip(METRICS, gaps[0, 1].tolist(), strict=True))
            decisions[key][method] = Prediction(choice, passed, penalties)
        methods[method] = Performance(
            len(grid),
            _counts(predicted[:, :, 1], actual[:, :, 1]),
            _counts(predicted[:, :, :2].any(axis=-1), actual[:, :, :2].any(axis=-1)),
            failures,
        )
    trials = []
    for (width, arm), gaps in measured.items():
        penalties = {k: _estimate(y) for k, y in zip(METRICS, gaps[:, 1].T, strict=True)}
        trials.append(Trial(width, arm, penalties, _choice(observed[width, arm], 0), decisions[width, arm]))
    return Report(tolerance, target, trials, methods)


def evaluate(root: Path, corpus: Path, tolerances: tuple[float, ...] = (TOLERANCE,)) -> Iterator[Report]:
    """Replay the two decisions and the hindsight choice for each target and tolerance."""
    if any(not math.isfinite(t) or t < 0 for t in tolerances):
        raise ValueError("Use finite nonnegative BPB tolerances")
    curves = paired_curves(root, corpus, dict.fromkeys(SIZES, 512), ARMS, pilot_ids=RUNS)
    observed, predictions = _grids(curves)
    for target in ("same", "4"):
        measured = _penalties(observed, target)
        forecasts = {key: _penalties(grid, target) for key, grid in predictions.items()}
        for tolerance in tolerances:
            yield _report(target, tolerance, measured, forecasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, nargs="+", default=(TOLERANCE,))
    args = parser.parse_args()
    for report in evaluate(args.root, args.corpus, tuple(args.tolerance)):
        print(json.dumps(asdict(report), allow_nan=False))


if __name__ == "__main__":
    main()
