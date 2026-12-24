# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Replay one-step 262K mean forecasts, with matched raw forecasts on cross.

    uv run python -m logbooks.169-mochiko-context.rolling_means \
        --panel cross --through 1024 --exclude-overlap

Each window uses three consecutive rolling four-save means and all strictly
smaller donors, predicting only the next mean. The cross raw comparison uses
rolling_262 on exactly the same origins and targets. D768 supplies local-only
diagnostics in by_width and d768_windows and is excluded from aggregate scores.

Pool bytes per source, then average book and code forecasts equally. Average
windows equally within width, then contributing widths equally. Terminal
includes only shorter final intervals. Errors subtract observations. A pass
requires at most .0005 absolute error on all five outputs. For mean_minus_raw,
negative error differences or positive pass differences favor averaging.
Intervals resample paired documents across both methods and all windows.
"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import horizon_262, mean_ladder, rolling_262
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .density_effect import PANELS_USED, PROJECT_OVERLAP
from .direct_262 import BUDGETS, LONG_TARGETS
from .direct_transfer import Panel
from .horizon_262 import GRID, METRICS
from .mean_doubling import _forecast
from .mean_ladder import MEANS, Curves
from .repeat_262 import GROUPS
from .rolling_262 import Scores, Summary, Window, _aggregate

GROUPINGS = ("all", "doubling", "terminal")
type Trial = tuple[Window, np.ndarray]


@dataclass(frozen=True)
class Replay:
    windows: list[Window]
    summary: dict[str, Summary]
    by_width: dict[str, Scores]
    d768_windows: list[Window]


@dataclass(frozen=True)
class Result:
    through: int
    exclude_overlap: str | None
    tolerance: float
    documents: dict[str, int]
    panels: dict[str, str]
    mean: Replay
    raw: Replay | None
    mean_minus_raw: dict[str, Scores]


def _trial(
    size: str, prefix: tuple[int, ...], target: int, predictions: dict[str, np.ndarray], actual: np.ndarray
) -> Trial:
    error = np.stack(list(predictions.values())) - actual
    point = {k: dict(zip(METRICS, e[0].tolist(), strict=True)) for k, e in zip(predictions, error, strict=True)}
    interval = "doubling" if target == 2 * prefix[-1] else "terminal"
    absolute = abs(error)
    worst = absolute.max(axis=-1)
    stats = np.stack((absolute[..., 3], absolute[..., 4], worst, worst <= TOLERANCE), axis=-1)
    return Window(size, prefix, target, interval, point), stats


def _summary(trials: list[Trial]) -> Replay:
    windows, scores, local = [], [], []
    by_width = {}
    for size in MEANS:
        rows = [w for w, _ in trials if w.recipient == size]
        data = [x for w, x in trials if w.recipient == size]
        by_width[size] = _aggregate(rows, data, "all").methods
        if size == "d768":
            local = rows
        else:
            windows.extend(rows)
            scores.extend(data)
    return Replay(windows, {g: _aggregate(windows, scores, g) for g in GROUPINGS}, by_width, local)


def _paired(means: list[Trial], raw: list[Trial]) -> dict[str, Scores]:
    windows, differences = [], []
    for (mean, m), (single, r) in zip(means, raw, strict=True):
        if mean.recipient == "d768":
            continue
        # Pair differences before reducing overlapping windows or taking quantiles.
        left = dict(zip(mean.error, m, strict=True))
        right = dict(zip(single.error, r, strict=True))
        shared = {k: v for k, v in mean.error.items() if k in right}
        windows.append(replace(mean, error=shared))
        differences.append(np.stack([left[k] - right[k] for k in shared]))
    return {g: _aggregate(windows, differences, g).methods for g in GROUPINGS}


def _raw(root: Path, panels: dict[str, Panel], through: int, exclude_overlap: str | None) -> Curves:
    keys = [(d, t) for d, grid in GRID.items() for t in (0, *grid) if d != "d2048" or t <= through]
    levels = np.mean(
        [horizon_262._read(root, tag, p, keys, [], exclude_overlap=exclude_overlap) for tag, p in panels.items()],
        axis=0,
    )
    curves: Curves = {d: {} for d in GRID}
    for (size, t), row in zip(keys, levels, strict=True):
        curves[size][t] = row
    return curves


def fit(root: Path, panels: dict[str, Panel], through: int, *, exclude_overlap: str | None = None) -> Result:
    """Score rolling triplets with D2048 reads bounded by through before opening any files."""
    cross = panels.keys() == set(GROUPS["cross"])
    if through not in LONG_TARGETS[-2:] or not (cross or panels.keys() == set(GROUPS["fresh"])):
        raise ValueError("Select a complete cross or fresh panel and a D2048 cutoff of 1024 or 1833")
    if not cross and exclude_overlap is not None:
        raise ValueError("Overlap exclusion requires the cross panel")
    plan = {d: tuple(t for t in steps if d != "d2048" or t <= through) for d, steps in MEANS.items()}
    _, documents, draws = mean_ladder._read(root, panels, plan, exclude_overlap)
    single = _raw(root, panels, through, exclude_overlap) if cross else {}
    means, raw = [], []
    for size, grid in plan.items():
        donors = [d for d in plan if BUDGETS[d] < BUDGETS[size]]
        for i, target in enumerate(grid[3:], 3):
            prefix = grid[i - 3 : i]
            spans = {}
            for d in donors:
                a, b = (t * BUDGETS[d] / BUDGETS[size] for t in (prefix[-1], target))
                if plan[d][0] <= a < b <= plan[d][-1]:
                    spans[d] = a, b
            estimates = {}
            for source, curves in draws.items():
                history = {t: curves[size][t] for t in prefix}
                estimates[source] = mean_ladder._predict(prefix, target, history, {d: curves[d] for d in donors}, spans)
            predictions = {k: (x + estimates["code"][k]) / 2 for k, x in estimates["book"].items()}
            truth = (draws["book"][size][target] + draws["code"][size][target]) / 2
            means.append(_trial(size, prefix, target, predictions, truth))
            if cross:
                history = {t: single[size][t] for t in prefix}
                if donors:
                    pred = rolling_262._predict(size, target, history, single[size][0], {d: single[d] for d in donors})
                else:
                    pred = _forecast(prefix, target, history)
                raw.append(_trial(size, prefix, target, pred, single[size][target]))
    return Result(
        through,
        exclude_overlap,
        TOLERANCE,
        documents,
        {tag: panel.sha256 for tag, panel in panels.items()},
        _summary(means),
        _summary(raw) if cross else None,
        _paired(means, raw) if cross else {},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--through", type=int, choices=LONG_TARGETS[-2:], required=True)
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    args = parser.parse_args()
    result = fit(args.root, panel_paths(args.corpus_dir, args.panel), args.through, exclude_overlap=args.exclude_overlap)
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
