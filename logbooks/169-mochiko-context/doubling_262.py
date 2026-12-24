# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast 262K extension from three saves and smaller-width gain per doubling.

    uv run python -m logbooks.169-mochiko-context.doubling_262 --recipient d2048 --origin 32

Only --verify U [U ...] opens later recipient scores. The forecast section
stays fixed. Each smaller width contributes one OLS slope fitted against
log2(updates) from update 8 through its last save, including the endpoint.
Primary holds mean 4K, 16K and 64K BPB over the three geometric saves and
adds the average donor G64 slope per doubling since their log-time center.
Full BPB is 64K BPB minus G64. Common applies donor slopes to every level.
Log fits only the recipient. Fraction and blend follow horizon_262.

Pool bytes within source and average sources equally. Refit on paired
document draws. Intervals condition on the runs. Error is forecast minus
measurement. Negative minus_hold favors the method on worst absolute error
across all five outputs. Absolute_minus_hold compares each output separately.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .chunk_effect import panel_paths
from .direct_262 import BUDGETS, Curve, _at
from .direct_transfer import Panel
from .dose import extrapolate
from .horizon_262 import GRID, ORIGINS, _read, _summary
from .repeat_262 import GROUPS, PANELS

FIRST_DONOR_STEP = 8
type Metrics = dict[str, Estimate]


@dataclass(frozen=True)
class Forecast:
    slopes: dict[str, Metrics]
    shared: Metrics
    targets: dict[int, dict[str, Metrics]]


@dataclass(frozen=True)
class Error:
    error: Metrics
    absolute_minus_hold: Metrics
    max_error: Estimate
    minus_hold: Estimate


@dataclass(frozen=True)
class Verification:
    actual: Metrics
    methods: dict[str, Error]


@dataclass(frozen=True)
class Result:
    recipient: str
    origin: int
    prefix: tuple[int, ...]
    donor_steps: dict[str, tuple[int, ...]]
    exclude_overlap: str | None
    forecast: dict[str, Forecast]
    verification: dict[str, dict[int, Verification]]


def _slope(curve: Curve, steps: tuple[int, ...]) -> np.ndarray:
    x = np.log2(steps)
    x -= x.mean()
    levels = np.stack([curve[t] for t in steps])
    return np.tensordot(x / (x @ x), levels - levels.mean(axis=0), axes=1)


def _verify(predictions: dict[str, np.ndarray], actual: np.ndarray) -> Verification:
    baseline = abs(predictions["hold"] - actual)
    methods = {}
    for name, prediction in predictions.items():
        error = prediction - actual
        worst = abs(error).max(axis=1)
        methods[name] = Error(
            _summary(error),
            _summary(abs(error) - baseline),
            _estimate(worst),
            _estimate(worst - baseline.max(axis=1)),
        )
    return Verification(_summary(actual), methods)


def _project(
    values: dict[tuple[str, int], np.ndarray],
    recipient: str,
    prefix: tuple[int, ...],
    donor_steps: dict[str, tuple[int, ...]],
) -> tuple[Forecast, dict[int, Verification]]:
    curves = {d: {t: values[d, t] for t in GRID[d]} for d in donor_steps}
    slopes = {d: _slope(curves[d], steps) for d, steps in donor_steps.items()}
    shared = np.mean(list(slopes.values()), axis=0)
    origin = prefix[-1]
    observed = np.stack([values[recipient, t] for t in prefix], axis=-1)
    mean, hold = observed.mean(axis=-1), observed[:, :, -1]
    targets, verification = {}, {}
    for target in GRID[recipient]:
        if target <= origin:
            continue
        doublings = np.log2(target / prefix[1])
        common = mean + doublings * shared
        primary = mean.copy()
        primary[:, 3] = mean[:, 2] - common[:, 4]
        local = extrapolate(list(prefix), target, observed.reshape(-1, len(prefix)))
        # Every registered origin and target maps inside every donor's grid.
        changes = []
        for d, curve in curves.items():
            a, b = (t * BUDGETS[d] / BUDGETS[recipient] for t in (origin, target))
            changes.append(_at(curve, b) - _at(curve, a))
        fraction = hold + np.mean(changes, axis=0)
        levels = {
            "primary": primary,
            "hold": hold,
            "mean": mean,
            "common": common,
            "log": local["log"].reshape(hold.shape),
            "fraction": fraction,
            "blend": (fraction + local["power-0.5"].reshape(hold.shape)) / 2,
        }
        # Derive G64 from the forecast levels for every control as well.
        predictions = {k: np.column_stack((v[:, :4], v[:, 2] - v[:, 3])) for k, v in levels.items()}
        targets[target] = {k: _summary(v) for k, v in predictions.items()}
        if (recipient, target) in values:
            verification[target] = _verify(predictions, values[recipient, target])
    return Forecast({d: _summary(s) for d, s in slopes.items()}, _summary(shared), targets), verification


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    origin: int,
    verify: tuple[int, ...] = (),
    *,
    exclude_overlap: str | None = None,
) -> Result:
    """Forecast all later saves with a sealed three-save recipient prefix."""
    if panels.keys() != set(GROUPS["cross"]) or not origin or origin not in ORIGINS[recipient]:
        raise ValueError("Use both cross panels and a registered positive origin")
    if len(set(verify)) != len(verify) or any(t <= origin or t not in GRID[recipient] for t in verify):
        raise ValueError("Verify only distinct later saves")
    prefix = (origin // 4, origin // 2, origin)
    donor_steps = {
        d: tuple(t for t in grid if t >= FIRST_DONOR_STEP) for d, grid in GRID.items() if BUDGETS[d] < BUDGETS[recipient]
    }
    keys = [(recipient, t) for t in prefix]
    # Fraction transfer can interpolate between saves earlier than the OLS window.
    keys.extend((d, t) for d in donor_steps for t in GRID[d])
    held = [(recipient, t) for t in verify]
    draws = {
        PANELS[tag][0]: _read(root, tag, panel, keys, held, exclude_overlap=exclude_overlap)
        for tag, panel in panels.items()
    }
    draws["book_code"] = (draws["book"] + draws["code"]) / 2
    forecast, verification = {}, {}
    for source, data in draws.items():
        values = dict(zip(keys + held, data, strict=True))
        forecast[source], verification[source] = _project(values, recipient, prefix, donor_steps)
    return Result(recipient, origin, prefix, donor_steps, exclude_overlap, forecast, verification)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--recipient", choices=ORIGINS, required=True)
    parser.add_argument("--origin", type=int, required=True)
    parser.add_argument("--verify", type=int, nargs="+", default=())
    parser.add_argument("--exclude-overlap", type=str.lower, metavar="HEX")
    args = parser.parse_args()
    panels = panel_paths(args.corpus_dir, "cross")
    result = fit(
        args.root, panels, args.recipient, args.origin, tuple(args.verify), exclude_overlap=args.exclude_overlap
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
