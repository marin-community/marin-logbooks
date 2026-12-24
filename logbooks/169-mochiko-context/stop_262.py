# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Choose a stop for the direct D2048 262K recipe from paired book and code forecasts.

    uv run python -m logbooks.169-mochiko-context.stop_262 --origin 128

The primary forecast blends fraction transfer and an inverse-root fit equally.
Each method compares the observed origin and its projected later saves with its
own projected endpoint. Choose the earliest save with at most .0005 extra BPB
at 4K, 16K, 64K and full, and at most .0005 lost G64, in both sources. Report
the equally weighted book_code comparison separately. Deltas are stop minus end.

Only --verify opens later D2048 scores, revealing the oracle on the 159 documents.
Add --fresh to recheck exactly the fixed choices vs the endpoint on the separate
192 documents. Selection fractions repeat selection on paired document draws.
Fixed pass fractions keep the chosen step. Reselected pass fractions apply the
draw's forecast choice to its paired observation on the original panel only.
Intervals condition on the training runs. Token ratios divide 1833 by the
selected stop, charging the entire prefix including the origin.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .direct_transfer import Panel
from .horizon_262 import GRID, METRICS, _predict, _read, _summary
from .repeat_262 import GROUPS, PANELS

RECIPIENT = "d2048"
END = GRID[RECIPIENT][-1]
METHODS = ("blend", "fraction", "inverse_root")
SIGNS = np.array([-1 if metric == "G64" else 1 for metric in METRICS])
# Arrays hold paired draws (point first), then saves, then the five metrics.
type Levels = dict[str, np.ndarray]


@dataclass(frozen=True)
class Domain:
    difference: dict[str, Estimate]
    passed: bool
    pass_fraction: float


@dataclass(frozen=True)
class Stop:
    domains: dict[str, Domain]
    worst_penalty: Estimate
    passed: bool
    pass_fraction: float


@dataclass(frozen=True)
class Choice:
    stop: int
    token_ratio: float
    fraction_saved: float
    selection_fraction: dict[int, float]


@dataclass(frozen=True)
class Forecast:
    choice: Choice
    stops: dict[int, Stop]


@dataclass(frozen=True)
class Fixed:
    stop: int
    passed: bool
    pass_fraction: float
    reselected_pass_fraction: float | None
    token_ratio: float | None
    fraction_saved: float | None


@dataclass(frozen=True)
class Verification:
    observed: dict[int, Stop]
    fixed: dict[str, Fixed]
    oracle: Choice | None


@dataclass(frozen=True)
class Result:
    origin: int
    endpoint: int
    tolerance: float
    exclude_overlap: str | None
    forecasts: dict[str, Forecast]
    cross: Verification | None
    fresh: Verification | None


def _checks(steps: tuple[int, ...], levels: Levels) -> tuple[dict[int, Stop], np.ndarray]:
    differences = {source: x - x[:, -1:] for source, x in levels.items()}
    differences["book_code"] = (differences["book"] + differences["code"]) / 2
    worst = {source: (delta * SIGNS).max(axis=2) for source, delta in differences.items()}
    both = np.maximum(worst["book"], worst["code"])
    if not np.isfinite(both).all() or steps[-1] != END or not np.all(both[:, -1] == 0):
        raise ValueError("Require finite differences and the full 1833-update endpoint")
    passed = both <= TOLERANCE
    stops = {}
    for i, t in enumerate(steps):
        domains = {}
        for source, delta in differences.items():
            eligible = worst[source][:, i] <= TOLERANCE
            domains[source] = Domain(_summary(delta[:, i]), bool(eligible[0]), float(eligible[1:].mean()))
        stops[t] = Stop(domains, _estimate(both[:, i]), bool(passed[0, i]), float(passed[1:, i].mean()))
    return stops, passed


def _choice(steps: tuple[int, ...], passed: np.ndarray) -> Choice:
    # The endpoint always passes its own comparison.
    selected = np.argmax(passed, axis=1)
    t = steps[selected[0]]
    frequencies = {u: float((selected[1:] == i).mean()) for i, u in enumerate(steps)}
    return Choice(t, END / t, 1 - t / END, frequencies)


def _verify(
    steps: tuple[int, ...], levels: Levels, forecasts: dict[str, Forecast], selection: dict[str, np.ndarray] | None
) -> Verification:
    observed, passed = _checks(steps, levels)
    fixed = {}
    for method, forecast in forecasts.items():
        choice = forecast.choice
        stop = observed[choice.stop]
        reselected = None
        if selection is not None:
            indices = np.argmax(selection[method][1:], axis=1)
            reselected = float(np.take_along_axis(passed[1:], indices[:, None], axis=1).mean())
        fixed[method] = Fixed(
            choice.stop,
            stop.passed,
            stop.pass_fraction,
            reselected,
            choice.token_ratio if stop.passed else None,
            choice.fraction_saved if stop.passed else None,
        )
    return Verification(observed, fixed, _choice(steps, passed) if selection is not None else None)


def fit(
    root: Path,
    panels: dict[str, Panel],
    origin: int = 128,
    *,
    verify: bool = False,
    fresh: dict[str, Panel] | None = None,
    exclude_overlap: str | None = None,
) -> Result:
    """Select on cross-panel forecasts and optionally verify the frozen choices."""
    if origin not in (32, 128) or panels.keys() != set(GROUPS["cross"]):
        raise ValueError("Use the cross books and projects with origin 32 or 128")
    if fresh is not None and (not verify or fresh.keys() != set(GROUPS["fresh"])):
        raise ValueError("Use both fresh panels with --verify")
    steps = tuple(t for t in GRID[RECIPIENT] if t >= origin)
    predictions: dict[str, Levels] = {m: {} for m in METHODS}
    observed = {}
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        held = steps[1:] if verify else ()
        rows = list(_predict(root, {tag: panel}, RECIPIENT, origin, held, exclude_overlap=exclude_overlap))
        if tuple(row[0] for row in rows) != steps[1:]:
            raise ValueError("Incomplete target grid")
        hold = rows[0][1]
        for method in METHODS:
            predictions[method][source] = np.stack([hold, *(row[2][method] for row in rows)], axis=1)
        if verify:
            observed[source] = np.stack([hold, *(row[-1] for row in rows)], axis=1)

    forecasts, selection = {}, {}
    for method, levels in predictions.items():
        reports, selection[method] = _checks(steps, levels)
        forecasts[method] = Forecast(_choice(steps, selection[method]), reports)
    cross = _verify(steps, observed, forecasts, selection) if verify else None
    independent = None
    if fresh is not None:
        required = tuple(sorted({END, *(f.choice.stop for f in forecasts.values())}))
        keys = [(RECIPIENT, t) for t in required]
        values = {PANELS[tag][0]: _read(root, tag, panel, keys, []).swapaxes(0, 1) for tag, panel in fresh.items()}
        independent = _verify(required, values, forecasts, None)
    return Result(origin, END, TOLERANCE, exclude_overlap, forecasts, cross, independent)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--origin", type=int, choices=(32, 128), default=128)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--exclude-overlap", help="Digest of one matching project262 example to omit on cross")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, "cross"),
        args.origin,
        verify=args.verify,
        fresh=panel_paths(args.corpus_dir, "fresh") if args.fresh else None,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
