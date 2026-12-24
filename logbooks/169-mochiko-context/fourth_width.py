# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extrapolate direct 262K training from D768, D1024 and D1536 to D2048.

    uv run python -m logbooks.169-mochiko-context.fourth_width
    uv run python -m logbooks.169-mochiko-context.fourth_width --absolute-only
    uv run python -m logbooks.169-mochiko-context.fourth_width --verify 64 128

The primary test at steps 64 through 1833 is fraction_log_width. At matched
fractions of the scheduled 262K budget, fit a line with intercept to each
donor's change from its own 65K parent against log hidden width. Evaluate at
D2048 and add its measured parent level. All three donors have equal weight
in the least-squares objective. Each fit uses the same three widths.

Compare with holding the parent, copying the nearest or mean available change,
and fitting absolute levels directly. Repeat at equal steps instead of equal
fractions. Interpolate only within positive log-update support. Report missing
widths for unsupported fits. --absolute-only reads no parents. Only --verify
opens named recipient extension scores.

One JSON line per target. Report paired 95% document bootstrap intervals,
conditional on these runs. Pool bytes within book and code, then weight both
equally in book_code. Errors subtract observations. Negative primary-minus-
method contrasts favor the primary on maximum absolute error or G64 error.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .chunk_effect import panel_paths
from .direct_262 import BUDGETS, Curve, _at
from .direct_transfer import Panel
from .dose import extrapolate
from .horizon_262 import GRID, METRICS, _read, _summary
from .repeat_262 import GROUPS

DONORS = ("d768", "d1024", "d1536")
RECIPIENT = "d2048"
PRIMARY = "fraction_log_width"
# Projecting the identity gives the three OLS prediction weights, identical
# across documents, horizons, metrics, clocks and both level and change fits.
WEIGHTS = extrapolate([int(d[1:]) for d in DONORS], int(RECIPIENT[1:]), np.eye(len(DONORS)))["log"]
type Metrics = dict[str, Estimate]


@dataclass(frozen=True)
class Error:
    signed: Metrics
    max_error: Estimate
    g64_absolute_error: Estimate
    primary_minus_method_max_error: Estimate | None
    primary_minus_method_g64_error: Estimate | None


@dataclass(frozen=True)
class Domain:
    forecast: dict[str, Metrics]
    primary_change: Metrics | None
    actual: Metrics | None
    actual_change: Metrics | None
    errors: dict[str, Error]


@dataclass(frozen=True)
class Result:
    target: int
    primary: bool
    absolute_only: bool
    exclude_overlap: str | None
    log_width_weights: dict[str, float]
    donor_updates: dict[str, dict[str, float]]
    unsupported: dict[str, list[str]]
    domains: dict[str, Domain]


def _predict(
    curves: dict[str, Curve], target: int, parent: np.ndarray | None
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]], dict[str, list[str]]]:
    forecast = {} if parent is None else {"hold": parent}
    support, unsupported = {}, {}
    for clock in ("fraction", "step"):
        at = {d: target * BUDGETS[d] / BUDGETS[RECIPIENT] if clock == "fraction" else float(target) for d in DONORS}
        times = {d: t for d, t in at.items() if GRID[d][0] <= t <= GRID[d][-1]}
        support[clock] = times
        missing = [d for d in DONORS if d not in times]
        if missing:
            unsupported[f"{clock}_absolute"] = missing
            if parent is not None:
                unsupported[f"{clock}_log_width"] = missing
        if not times:
            if parent is not None:
                unsupported[f"{clock}_mean"] = unsupported[f"{clock}_nearest"] = missing
            continue

        levels = np.stack([_at(curves[d], t) for d, t in times.items()])
        if not missing:
            forecast[f"{clock}_absolute"] = np.tensordot(WEIGHTS, levels, axes=1)
        if parent is not None:
            change = levels - np.stack([curves[d][0] for d in times])
            forecast[f"{clock}_nearest"] = parent + change[-1]
            forecast[f"{clock}_mean"] = parent + change.mean(axis=0)
            if not missing:
                forecast[f"{clock}_log_width"] = parent + np.tensordot(WEIGHTS, change, axes=1)
    return forecast, support, unsupported


def _report(forecast: dict[str, np.ndarray], actual: np.ndarray | None) -> Domain:
    parent = forecast.get("hold")
    primary = forecast.get(PRIMARY)
    errors = {}
    if actual is not None:
        residual = {k: v - actual for k, v in forecast.items()}
        worst = {k: abs(x).max(axis=1) for k, x in residual.items()}
        g64 = {k: abs(x[:, METRICS.index("G64")]) for k, x in residual.items()}
        for k, delta in residual.items():
            compare = primary is not None and k != PRIMARY
            errors[k] = Error(
                _summary(delta),
                _estimate(worst[k]),
                _estimate(g64[k]),
                _estimate(worst[PRIMARY] - worst[k]) if compare else None,
                _estimate(g64[PRIMARY] - g64[k]) if compare else None,
            )
    return Domain(
        {k: _summary(x) for k, x in forecast.items()},
        _summary(primary - parent) if primary is not None and parent is not None else None,
        _summary(actual) if actual is not None else None,
        _summary(actual - parent) if parent is not None and actual is not None else None,
        errors,
    )


def fit(
    root: Path,
    panels: dict[str, Panel],
    verify: tuple[int, ...] = (),
    *,
    absolute_only: bool = False,
    exclude_overlap: str | None = None,
) -> Iterator[Result]:
    """Project all registered D2048 saves and reveal only requested extension outcomes."""
    tags = GROUPS["cross"]
    if panels.keys() != set(tags) or not set(verify) <= set(GRID[RECIPIENT]) or len(set(verify)) != len(verify):
        raise ValueError("Use the cross panel and distinct registered D2048 targets")
    keys = [(d, t) for d in DONORS for t in GRID[d]]
    if not absolute_only:
        keys += [(d, 0) for d in (*DONORS, RECIPIENT)]
    held = [(RECIPIENT, t) for t in verify]
    # Rows are paired by sorted UID within a source across all widths and steps.
    books, code = [_read(root, tag, panels[tag], keys, held, exclude_overlap=exclude_overlap) for tag in tags]
    values = dict(zip(keys + held, np.stack((books, code, (books + code) / 2), axis=1), strict=True))
    curves = {d: {t: values[s, t] for s, t in keys if s == d} for d in DONORS}
    parent = values.get((RECIPIENT, 0))
    for target in GRID[RECIPIENT]:
        predictions, support, unsupported = _predict(curves, target, parent)
        actual = values.get((RECIPIENT, target))
        domains = {}
        for i, name in enumerate(("book", "code", "book_code")):
            domains[name] = _report({k: v[i] for k, v in predictions.items()}, actual[i] if actual is not None else None)
        yield Result(
            target,
            target >= 64 and not absolute_only,
            absolute_only,
            exclude_overlap,
            dict(zip(DONORS, WEIGHTS.tolist(), strict=True)),
            support,
            unsupported,
            domains,
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--absolute-only", action="store_true")
    parser.add_argument("--verify", type=int, nargs="+", choices=GRID[RECIPIENT], default=())
    parser.add_argument("--exclude-overlap", type=str.lower, metavar="HEX")
    args = parser.parse_args()
    for row in fit(
        args.root,
        panel_paths(args.corpus_dir, "cross"),
        tuple(args.verify),
        absolute_only=args.absolute_only,
        exclude_overlap=args.exclude_overlap,
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
