# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay next-save 262K forecasts on the paired book and project panels.

    uv run python -m logbooks.169-mochiko-context.rolling_262 --through 256

Read the completed smaller runs and only the named D2048 prefix. Each fit
receives three recipient saves and strictly smaller trajectories. D768 has
no smaller donor and serves only as a donor. Parent_fraction uses just the
65K parent and the same donors. Primary and common use doubling_262's shared
G64 slope with flat short losses and shared slopes for all levels respectively.

Pool bytes by source, then average books and code equally. Errors are forecast
minus actual. Average losses within a trajectory before averaging trajectories.
A pass requires all five absolute errors at most 0.0005 BPB. Negative method
differences favor lower errors, positive differences favor more passes.
Intervals resample documents jointly across windows, conditional on these runs.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .direct_262 import BUDGETS, LONG_TARGETS, Curve, _at
from .direct_transfer import Panel
from .dose import extrapolate
from .doubling_262 import FIRST_DONOR_STEP, _slope
from .horizon_262 import GRID, METRICS, ORIGINS, _read
from .repeat_262 import GROUPS

STATISTICS = ("full_mae", "g64_mae", "mean_worst", "pass_rate")
type Scores = dict[str, dict[str, Estimate]]


@dataclass(frozen=True)
class Window:
    recipient: str
    prefix: tuple[int, ...]
    target: int
    interval: str
    error: dict[str, dict[str, float]]


@dataclass(frozen=True)
class Summary:
    windows: dict[str, int]
    methods: Scores
    minus_hold: Scores
    minus_log: Scores


@dataclass(frozen=True)
class Result:
    through: int
    exclude_overlap: str | None
    tolerance: float
    windows: list[Window]
    summary: dict[str, Summary]


def _predict(
    size: str, target: int, prefix: Curve, parent: np.ndarray, donors: dict[str, Curve]
) -> dict[str, np.ndarray]:
    first, middle, origin = prefix
    observed = np.stack(list(prefix.values()), axis=-1)
    hold = prefix[origin]
    local = extrapolate([first, middle, origin], target, observed.reshape(-1, 3))
    inverse = local["power-0.5"].reshape(hold.shape)
    slopes, increments, from_parent = [], [], []
    for donor, curve in donors.items():
        slopes.append(_slope(curve, tuple(t for t in curve if t >= FIRST_DONOR_STEP)))
        a, b = (t * BUDGETS[donor] / BUDGETS[size] for t in (origin, target))
        # All registered next saves have full donor support. _at rejects extrapolation.
        end = _at(curve, b)
        increments.append(end - _at(curve, a))
        from_parent.append(end - curve[0])
    mean = observed.mean(axis=-1)
    common = mean + np.log2(target / middle) * np.mean(slopes, axis=0)
    primary = mean.copy()
    primary[:, 3] = mean[:, 2] - common[:, 4]
    fraction = hold + np.mean(increments, axis=0)
    levels = {
        "hold": hold,
        "mean": mean,
        "log": local["log"].reshape(hold.shape),
        "inverse_root": inverse,
        "common": common,
        "primary": primary,
        "fraction": fraction,
        "blend": (fraction + inverse) / 2,
        "parent_fraction": parent + np.mean(from_parent, axis=0),
    }
    return {k: np.column_stack((v[:, :4], v[:, 2] - v[:, 3])) for k, v in levels.items()}


def _aggregate(windows: list[Window], scores: list[np.ndarray], group: str) -> Summary:
    selected = [(w.recipient, s) for w, s in zip(windows, scores, strict=True) if group in ("all", w.interval)]
    counts = Counter(size for size, _ in selected)
    pooled = np.sum([s / counts[size] for size, s in selected], axis=0) / len(counts)
    by_method = dict(zip(windows[0].error, pooled, strict=True))

    def metrics(baseline: str | None = None) -> Scores:
        reference = by_method[baseline] if baseline else 0
        return {
            name: {k: _estimate(v) for k, v in zip(STATISTICS, (data - reference).T, strict=True)}
            for name, data in by_method.items()
            if name != baseline
        }

    return Summary(dict(counts), metrics(), metrics("hold"), metrics("log"))


def fit(root: Path, panels: dict[str, Panel], through: int, *, exclude_overlap: str | None = None) -> Result:
    """Score one step beyond each geometric prefix, bounding reads before opening score files."""
    if panels.keys() != set(GROUPS["cross"]) or through not in LONG_TARGETS:
        raise ValueError("Use both cross panels and a registered D2048 continuation endpoint")
    keys = [(d, t) for d, grid in GRID.items() for t in (0, *grid) if d != "d2048" or t <= through]
    data = np.mean(
        [_read(root, tag, panel, keys, [], exclude_overlap=exclude_overlap) for tag, panel in panels.items()], axis=0
    )
    curves: dict[str, Curve] = {d: {} for d in GRID}
    for (d, t), values in zip(keys, data, strict=True):
        curves[d][t] = values

    windows, scores = [], []
    for size, origins in ORIGINS.items():
        donors = {d: curve for d, curve in curves.items() if BUDGETS[d] < BUDGETS[size]}
        for origin in origins:
            if not origin:
                continue
            target = GRID[size][GRID[size].index(origin) + 1]
            if target not in curves[size]:
                break
            prefix = {t: curves[size][t] for t in (origin // 4, origin // 2, origin)}
            predictions = _predict(size, target, prefix, curves[size][0], donors)
            error = np.stack(list(predictions.values())) - curves[size][target]
            point = {k: dict(zip(METRICS, e[0].tolist(), strict=True)) for k, e in zip(predictions, error, strict=True)}
            interval = "doubling" if target == 2 * origin else "terminal"
            windows.append(Window(size, tuple(prefix), target, interval, point))
            absolute = np.abs(error)
            worst = absolute.max(axis=-1)
            scores.append(np.stack((absolute[..., 3], absolute[..., 4], worst, worst <= TOLERANCE), axis=-1))

    summary = {k: _aggregate(windows, scores, k) for k in ("all", "doubling", "terminal")}
    return Result(through, exclude_overlap, TOLERANCE, windows, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--through", type=int, choices=LONG_TARGETS, required=True)
    parser.add_argument("--exclude-overlap", type=str.lower, metavar="HEX")
    args = parser.parse_args()
    result = fit(args.root, panel_paths(args.corpus_dir, "cross"), args.through, exclude_overlap=args.exclude_overlap)
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
