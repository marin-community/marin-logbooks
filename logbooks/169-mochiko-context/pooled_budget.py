# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Pool smaller-run changes in common loss and context use for 65K budget decisions.

    uv run python -m logbooks.169-mochiko-context.pooled_budget \
        --root SCORES --corpus PANEL --origin 128 --design pair replay
    uv run python -m logbooks.169-mochiko-context.pooled_budget \
        --root SCORES --corpus PANEL --origin 256 --design growing choose d2048
    uv run python -m logbooks.169-mochiko-context.pooled_budget \
        --root SCORES --corpus PANEL --origin 128 --design growing project 16g PILOT_ID

For a new pilot, project limits donors to completed smaller widths from
the original replay. It reads the new pilot only through the origin unless
--through 256 or --through 512 is requested to check a frozen forecast.

At each origin b, forecast the change to t in M = (short + full)/2 and
G = short - full. Estimate each smaller width's M change by averaging its
same-attention arms. Keep its G change recipe-specific. Take the median
across widths in each coordinate. Average that estimate with the recipient's
own change from b/4 to b times (1 - sqrt(b/t)). Reconstruct M +/- G/2.
Pair tests 4x and 16x standard. Growing tests 16x with 4x and 16x growing
donors. Standard uses only 4x throughout. The donor pool requires every
designated smaller trajectory through 512, excluding d512 throughout.

Endpoint errors compare with 512. Joint miss checks absolute error on any
of the three metrics. Decision miss charges only regressions at the chosen
budget relative to 512. Savings include the recipient prefix and exclude
completed donors. Positive pooled_minus values favor pooling for savings
and favor the comparator for all errors. Intervals resample documents at
fixed runs. Omission checks delete a whole width and rebuild donor sets.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .budget_decision import BUDGETS, TOLERANCE, _at, _gaps, _row, _select
from .exposure import _weight
from .forecast import ACTIVE
from .forecast_bands import DESIGNS, METRICS, Curve, _predict, _widths, paired_curves
from .horizon import PILOT

DONOR_ARMS = {"standard": ("4",), "pair": ("4", "16"), "growing": ("4g", "16g")}
COMPARATORS = ("hold", "blend")
OUTCOMES = ("short_mae", "full_mae", "gain_mae", "mean_max_error", "joint_miss", "saved", "decision_miss", "excess")


@dataclass(frozen=True)
class Trial:
    width: str
    donors: tuple[str, ...]
    arm: str
    forecast_512: dict[str, dict[str, float]]
    chosen_updates: dict[str, int]
    actual_512: dict[str, float] | None
    met_target: dict[str, bool] | None


@dataclass(frozen=True)
class Report:
    design: str
    origin: int
    tolerance: float
    trials: list[Trial]
    performance: dict[str, dict[str, Estimate]]
    pooled_minus: dict[str, dict[str, Estimate]]
    mean_max_error_by_width: dict[str, dict[str, float]]
    mean_max_error_without_width: dict[str, dict[str, float]]


def _forecasts(prefix: Curve, donors: list[Curve], target: int, columns: list[int]) -> dict[str, np.ndarray]:
    """Keep the original comparators on the matched arm of the closest smaller width."""
    b = max(prefix)
    nearest = {t: y[:, columns] for t, y in donors[-1].items()}
    estimates = _predict(prefix, nearest, b, target)
    changes = np.stack([d[target] - d[b] for d in donors])
    # Axes are width, draw, arm, metric. Give each width one vote.
    midpoint = np.median(changes[..., :2].mean(axis=(2, 3)), axis=0)[:, None]
    gain = np.median(changes[:, :, columns, 2], axis=0)
    transfer = np.stack([midpoint + gain / 2, midpoint - gain / 2], axis=-1)
    current = prefix[b][..., :2]
    local = _weight(b // 4, b, target) * (current - prefix[b // 4][..., :2])
    losses = current + (transfer + local) / 2
    estimates["pooled"] = np.concatenate((losses, losses[..., :1] - losses[..., 1:]), axis=-1)
    return estimates


def _evaluate(
    curves: dict[str, Curve], design: str, origin: int, tolerance: float, recipient: str | None
) -> tuple[list[Trial], dict[str, np.ndarray]]:
    arms = DESIGNS[design]
    columns = [DONOR_ARMS[design].index(arm) for arm in arms]
    budgets = BUDGETS[BUDGETS.index(origin) :]
    widths = list(curves)
    trials = []
    scores: dict[str, list[np.ndarray]] = {}
    for i, width in enumerate(widths[1:], 1):
        if recipient and width != recipient:
            continue
        # A width also used as a donor can contain an extra growing arm.
        run = curves[width]
        if run[origin].shape[1] != len(arms):
            run = {t: y[:, columns] for t, y in run.items()}
        prefix = {t: y for t, y in run.items() if t <= origin}
        donors = [curves[w] for w in widths[:i]]
        forecasts = [_forecasts(prefix, donors, t, columns) for t in budgets[1:]]
        stops = {}
        missed = {}
        actual = None
        if recipient is None:
            actual = _gaps(np.stack([run[t] for t in budgets], axis=-2))
            stops["oracle"] = np.array(budgets)[_select(actual, tolerance)]

        for method, endpoint in forecasts[-1].items():
            predicted = np.stack([prefix[origin], *(f[method] for f in forecasts)], axis=-2)
            choices = _select(_gaps(predicted), tolerance)
            stops[method] = np.array(budgets)[choices]
            if actual is None:
                continue
            errors = abs(endpoint - run[budgets[-1]])
            worst = errors.max(axis=-1)
            excess = np.maximum(_at(actual, choices).max(axis=-1) - tolerance, 0)
            missed[method] = excess > 0
            saved = 1 - stops[method] / budgets[-1]
            values = (*np.moveaxis(errors, -1, 0), worst, worst > tolerance, saved, missed[method], excess)
            scores.setdefault(method, []).append(np.stack(values, axis=-1).mean(axis=1))
        for j, arm in enumerate(arms):
            trials.append(
                Trial(
                    width,
                    tuple(widths[:i]),
                    arm,
                    {key: dict(zip(METRICS, y[0, j].tolist(), strict=True)) for key, y in forecasts[-1].items()},
                    {key: int(y[0, j]) for key, y in stops.items()},
                    _row(run[budgets[-1]], j) if actual is not None else None,
                    {key: not bool(y[0, j]) for key, y in missed.items()} if missed else None,
                )
            )
    return trials, {k: np.stack(v, axis=1) for k, v in scores.items()}


def _summary(values: np.ndarray) -> dict[str, Estimate]:
    return dict(zip(OUTCOMES, map(_estimate, values.T), strict=True))


def _max_error(scores: dict[str, np.ndarray]) -> dict[str, float]:
    return {k: float(y[0, :, OUTCOMES.index("mean_max_error")].mean()) for k, y in scores.items()}


def evaluate(
    root: Path,
    corpus: Path,
    *,
    design: str = "pair",
    origin: int = 128,
    tolerance: float = TOLERANCE,
    recipient: str | None = None,
) -> Report:
    """Run sealed forecasts or replay all held widths, with paired differences and deletion checks."""
    if origin not in BUDGETS[:-1] or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected a 128 or 256 origin and finite nonnegative BPB tolerance")
    widths = _widths(design)[1:]
    if recipient is not None:
        if recipient not in widths[1:]:
            raise ValueError("Need a recipient with at least one smaller complete donor")
        widths = widths[: widths.index(recipient) + 1]
    end = BUDGETS[-1]
    # Both calls validate the same corpus and use the same document order and draw seed.
    curves = paired_curves(root, corpus, {w: end for w in widths[:-1]}, DONOR_ARMS[design])
    curves.update(paired_curves(root, corpus, {widths[-1]: origin if recipient else end}, DESIGNS[design]))
    trials, scores = _evaluate(curves, design, origin, tolerance, recipient)
    if recipient:
        return Report(design, origin, tolerance, trials, {}, {}, {}, {})

    means = {key: y.mean(axis=1) for key, y in scores.items()}
    performance = {key: _summary(y) for key, y in means.items()}
    differences = {key: _summary(means["pooled"] - means[key]) for key in COMPARATORS}
    by_width = {w: _max_error({k: v[:, i : i + 1] for k, v in scores.items()}) for i, w in enumerate(widths[1:])}
    without = {}
    observed = {w: {t: y[:1] for t, y in curve.items()} for w, curve in curves.items()}
    for drop in widths:
        reduced = {w: curve for w, curve in observed.items() if w != drop}
        _, losses = _evaluate(reduced, design, origin, tolerance, None)
        without[drop] = _max_error(losses)
    return Report(design, origin, tolerance, trials, performance, differences, by_width, without)


@dataclass(frozen=True)
class Projection:
    pilot: str
    donors: tuple[str, ...]
    origin: int
    target: int
    method: str
    forecast: dict[str, Estimate]
    chosen_updates: int
    actual: dict[str, Estimate] | None
    error: dict[str, Estimate] | None


def project(
    root: Path,
    corpus: Path,
    *,
    pilot: str,
    arm: str,
    design: str,
    origin: int,
    tolerance: float = TOLERANCE,
    through: int | None = None,
) -> list[Projection]:
    """Predict a new rung without adding it to the frozen retrospective ladder."""
    match = PILOT.fullmatch(pilot)
    if not match or match[1] not in ACTIVE or match[2] != "65k" or arm not in DESIGNS[design]:
        raise ValueError("Supply a Mochiko 65K pilot for an arm of the selected design")
    if match[3] != f"x{arm.removesuffix('g')}":
        raise ValueError("The requested donor arm uses a different mixture weight from the new pilot")
    if origin not in BUDGETS[:-1] or (through is not None and through not in BUDGETS[BUDGETS.index(origin) + 1 :]):
        raise ValueError("Check only a future budget from a measured origin")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected finite nonnegative BPB tolerance")
    size = match[1]
    smaller = {s: BUDGETS[-1] for s in _widths(design)[1:] if ACTIVE[s] < ACTIVE[size]}
    if not smaller:
        raise ValueError("Need at least one smaller donor")
    donor_arms = DONOR_ARMS[design]
    donors = paired_curves(root, corpus, smaller, donor_arms)
    curves = paired_curves(root, corpus, {size: through or origin}, (arm,), pilot_ids={(size, arm): pilot})
    prefix = {t: values for t, values in curves[size].items() if t <= origin}
    budgets = BUDGETS[BUDGETS.index(origin) :]
    forecasts = {t: _forecasts(prefix, list(donors.values()), t, [donor_arms.index(arm)]) for t in budgets[1:]}

    def estimates(draws: np.ndarray) -> dict[str, Estimate]:
        return dict(zip(METRICS, map(_estimate, draws[:, 0, :].T), strict=True))

    rows = []
    for method in forecasts[budgets[-1]]:
        path = np.stack([prefix[origin], *(f[method] for f in forecasts.values())], axis=-2)
        choice = budgets[int(_select(_gaps(path), tolerance)[0, 0])]
        for t, candidates in forecasts.items():
            prediction = candidates[method]
            observed = curves[size].get(t)
            rows.append(
                Projection(
                    pilot,
                    tuple(donors),
                    origin,
                    t,
                    method,
                    estimates(prediction),
                    choice,
                    estimates(observed) if observed is not None else None,
                    estimates(prediction - observed) if observed is not None else None,
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--design", choices=DONOR_ARMS, default="pair")
    parser.add_argument("--origin", type=int, choices=BUDGETS[:-1], default=BUDGETS[0])
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("replay")
    commands.add_parser("choose").add_argument("recipient")
    trial = commands.add_parser("project")
    trial.add_argument("arm")
    trial.add_argument("pilot")
    trial.add_argument("--through", type=int, choices=BUDGETS[1:])
    args = vars(parser.parse_args())
    if "pilot" in args:
        for row in project(**args):
            print(json.dumps(asdict(row), allow_nan=False))
        return
    print(json.dumps(asdict(evaluate(**args)), allow_nan=False))


if __name__ == "__main__":
    main()
