# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare a 262K cut mean with ordinary training at the same measured cost.

    uv run python -m logbooks.169-mochiko-context.equal_time --recipient d1024 \
        --panel cross --arm cut7 --costs PREVIOUS_ORDINARY ORDINARY CUT

Supply three cumulative times or GPU hours on the same clock. Interpolate
updates linearly in cost, then BPB in log updates (linear as sensitivity).
The cut arm passes noninferiority at .0005 on all five metrics. Strict keeps
the short allowances but requires no worse full loss or G64. The inverse
calculation finds a common ordinary stop meeting those same strict conditions
against the cut. Ratios divide ordinary cost by cut cost.

Censoring is local to the two observed markers. Left means already passing,
right means any later match needs more time with remaining deficits shrinking.
Conflicting trends give no bound. Report conditional crossing percentiles and
conservative percentile bounds with unsupported tails left null. Intervals
pair documents conditional on the costs, interpolation and training runs.

Only --verify-shorter opens a fresh ordinary control at the nearest integer
stop. Both original and rounded errors subtract the measured shorter control
from the ordinary forecast. The treatment contrast is cut minus shorter.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .budget_decision import TOLERANCE
from .chunk_boundary import ADAPTIVE_PILOTS, CUT_PERIODS, long_cut_saves
from .chunk_effect import panel_paths
from .contrast_effect import Joint
from .density_effect import PANELS_USED, PROJECT_OVERLAP
from .direct_transfer import Panel
from .endpoint_budget import Summary, _report
from .exposure_clock import _plans
from .horizon_262 import GRID
from .interpolate import Endpoint
from .long_interleave import _identity
from .mean_horizon import _domains, _joint
from .mean_ladder import _paths
from .repeat_262 import GROUPS
from .risk_interleave import PanelMeans
from .stop_262 import SIGNS
from .temporal_mean import SHORTER_CONTROLS
from .terminal_cut import SIZE, _standalone

ARMS = ("half4", *(f"cut{k}" for k in CUT_PERIODS))
LIMITS = np.array([TOLERANCE, TOLERANCE, TOLERANCE, 0, 0])
type Bounds = tuple[float | None, float | None]


@dataclass(frozen=True)
class Costs:
    previous: float
    ordinary: float
    cut: float

    def fraction(self) -> float:
        values = self.previous, self.ordinary, self.cut
        if not all(math.isfinite(x) for x in values) or not (
            0 < self.previous < self.ordinary and self.previous <= self.cut <= self.ordinary
        ):
            raise ValueError("Use positive finite costs with cut bracketed by increasing ordinary costs")
        return (self.cut - self.previous) / (self.ordinary - self.previous)


@dataclass(frozen=True)
class Match:
    status: str
    updates_in_bracket: Bounds
    ratio_bounds: Bounds
    counts: dict[str, int]
    ratio_95_bounds: Bounds
    crossing_ratio_95: Bounds


@dataclass(frozen=True)
class Comparison:
    weight: float
    ordinary: Summary
    cut_minus_ordinary: Summary
    noninferior: dict[str, Joint]
    strict: dict[str, Joint]
    earliest: dict[str, Match]


@dataclass(frozen=True)
class PredictionCheck:
    rounded_weight: float
    rounded_ordinary: Summary
    rounded_cut_minus_ordinary: Summary
    error: Summary
    rounded_error: Summary
    max_error: dict[str, Estimate]
    rounded_max_error: dict[str, Estimate]


@dataclass(frozen=True)
class Shorter:
    window: tuple[int, ...]
    sources: tuple[Endpoint, ...]
    levels: Summary
    cut_minus_shorter: Summary
    short_guard: dict[str, Joint]
    noninferior: dict[str, Joint]
    strict: dict[str, Joint]
    log: PredictionCheck
    linear: PredictionCheck


@dataclass(frozen=True)
class Result:
    recipient: str
    pilot: bool
    arm: str
    costs: Costs
    previous_window: tuple[int, ...]
    target_window: tuple[int, ...]
    equivalent_ordinary_update: float
    checkpoints: dict[str, str]
    panels: dict[str, str]
    documents: dict[str, int]
    exclude_overlap: str | None
    previous: Summary
    ordinary: Summary
    cut: Summary
    log: Comparison
    linear: Comparison
    verification: Shorter | None


def _tail(values: np.ndarray, *, lower: bool) -> float | None:
    # For each tail put every missing bound on its least informative side.
    finite = np.sort(values[np.isfinite(values)])
    index = math.floor(0.025 * (len(values) - 1)) - (len(values) - len(finite))
    if index < 0:
        return None
    return float(finite[index] if lower else finite[-1 - index])


def _match(a: np.ndarray, b: np.ndarray, steps: tuple[int, int], costs: Costs, *, log: bool) -> Match:
    """Intersect all linear inequalities (1-z) a + z b <= 0 on [0,1], draw by draw."""
    crossing = np.divide(a, a - b, where=(a > 0) != (b > 0), out=np.zeros_like(a))
    lo = np.where((a > 0) & (b <= 0), crossing, 0).max(axis=1)
    hi = np.where((a <= 0) & (b > 0), crossing, 1).min(axis=1)
    possible = (lo <= hi) & ~((a > 0) & (b > 0)).any(axis=1)
    left = (a <= 0).all(axis=1)
    exact = possible & ~left
    # If a still-violated constraint worsened or stayed flat, the bracket
    # cannot distinguish a missed earlier match from one still to come.
    right = ~possible & ((b <= 0) | (b < a)).all(axis=1)
    cases = {
        "crossing": np.asarray(exact),
        "left": np.asarray(left),
        "right": np.asarray(right),
        "unresolved": np.asarray(~(possible | right)),
    }
    first, last = steps

    def updates(z: np.ndarray) -> np.ndarray:
        if log:
            return first * np.power(last / first, z)
        return first + (last - first) * z

    entry = updates(lo)
    fraction = (entry - first) / (last - first)
    ratio = (costs.previous + (costs.ordinary - costs.previous) * fraction) / costs.cut
    lower = np.where(exact, ratio, np.where(right, costs.ordinary / costs.cut, np.nan))
    upper = np.where(possible, ratio, np.nan)
    crossings = ratio[1:][exact[1:]]
    return Match(
        next(k for k, mask in cases.items() if mask[0]),
        (float(entry[0]), float(updates(hi)[0])) if possible[0] else (None, None),
        (float(lower[0]) if np.isfinite(lower[0]) else None, float(upper[0]) if possible[0] else None),
        {k: int(mask[1:].sum()) for k, mask in cases.items()},
        (_tail(lower[1:], lower=True), _tail(upper[1:], lower=False)),
        (float(np.quantile(crossings, 0.025)), float(np.quantile(crossings, 0.975))) if len(crossings) else (None, None),
    )


def _limits(delta: np.ndarray) -> dict[str, np.ndarray]:
    limits = {s: values * SIGNS - LIMITS for s, values in _domains(delta).items()}
    limits["both_sources"] = np.column_stack([limits["book"], limits["code"]])
    return limits


def _weight(steps: tuple[int, int], fraction: float, *, log: bool) -> float:
    first, last = steps
    if log:
        return math.log((first + fraction * (last - first)) / first) / math.log(last / first)
    return fraction


def _checks(delta: np.ndarray) -> tuple[dict[str, Joint], dict[str, Joint], dict[str, Joint]]:
    penalty = np.stack(list(_domains(delta).values())) * SIGNS
    short = _joint((penalty[..., :3] <= TOLERANCE).all(axis=-1))
    return short, _joint((penalty <= TOLERANCE).all(axis=-1)), _joint((penalty <= LIMITS).all(axis=-1))


def _compare(
    previous: np.ndarray,
    ordinary: np.ndarray,
    cut: np.ndarray,
    steps: tuple[int, int],
    costs: Costs,
    *,
    log: bool,
) -> Comparison:
    weight = _weight(steps, costs.fraction(), log=log)
    interpolated = (1 - weight) * previous + weight * ordinary
    # Interpolate paired changes directly to keep exact ties at zero.
    delta = (1 - weight) * (cut - previous) + weight * (cut - ordinary)
    _, noninferior, strict = _checks(delta)
    a, b = _limits(previous - cut), _limits(ordinary - cut)
    return Comparison(
        weight,
        _report(interpolated),
        _report(delta),
        noninferior,
        strict,
        {k: _match(v, b[k], steps, costs, log=log) for k, v in a.items()},
    )


def _verify(
    draws: dict[str, np.ndarray],
    steps: tuple[int, int],
    fraction: float,
    window: tuple[int, ...],
    sources: tuple[Endpoint, ...],
) -> Shorter:
    previous, ordinary, cut, shorter = (draws[k] for k in ("previous", "ordinary", "cut", "shorter"))
    stop_fraction = (window[-1] - steps[0]) / (steps[1] - steps[0])

    def worst(errors: np.ndarray) -> dict[str, Estimate]:
        return {k: _estimate(abs(v).max(axis=1)) for k, v in _domains(errors).items()}

    def check(*, log: bool) -> PredictionCheck:
        weight = _weight(steps, fraction, log=log)
        rounded = _weight(steps, stop_fraction, log=log)
        prediction = (1 - rounded) * previous + rounded * ordinary
        error = (1 - weight) * previous + weight * ordinary - shorter
        adjusted = prediction - shorter
        return PredictionCheck(
            rounded,
            _report(prediction),
            _report(cut - prediction),
            _report(error),
            _report(adjusted),
            worst(error),
            worst(adjusted),
        )

    delta = cut - shorter
    return Shorter(window, sources, _report(shorter), _report(delta), *_checks(delta), check(log=True), check(log=False))


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    arm: str,
    costs: Costs,
    *,
    pilot: bool = False,
    exclude_overlap: str | None = None,
    verify_shorter: bool = False,
) -> Result:
    """Compare one seed-zero cut and two matched ordinary rolling means."""
    fraction = costs.fraction()
    if recipient not in GRID or (pilot and recipient != SIZE) or arm not in ARMS:
        raise ValueError("Select a registered cut and width. Only d2048 supports --pilot")
    tags = next((GROUPS[k] for k in PANELS_USED if panels.keys() == set(GROUPS[k])), None)
    if not tags or (exclude_overlap is not None and "project262" not in panels):
        raise ValueError("Supply a complete cross or fresh panel. Exclusion requires cross")
    saves = long_cut_saves(recipient) if pilot else GRID[recipient]
    window, steps = saves[-4:], (saves[-2], saves[-1])
    plans = _plans(recipient, window)
    if arm in plans:
        treatment = plans[arm][1]
    elif pilot:
        period = int(arm.removeprefix("cut"))
        treatment = (
            f"262x16longcut{period}mean-u{steps[1]}",
            _standalone(recipient, ADAPTIVE_PILOTS[recipient, period], window),
        )
    else:
        raise ValueError("Terminal D2048 period 4 uses two chunks. Select half4")
    means = PanelMeans(root, panels, recipient, exclude_overlap)
    book, code = tags
    if exclude_overlap is not None:
        code = "excluded_project262"
    inputs = {
        "previous": (f"262x16dirmean-u{steps[0]}", _paths(recipient, steps[0])),
        "ordinary": plans["direct"][1],
        "cut": treatment,
    }
    equivalent = steps[0] + fraction * (steps[1] - steps[0])
    if verify_shorter:
        if (recipient, arm) not in SHORTER_CONTROLS:
            raise ValueError("No registered shorter control for this width and cut")
        run, offsets = SHORTER_CONTROLS[recipient, arm]
        if round(equivalent) != offsets[-1]:
            raise ValueError(f"Expected costs rounding to the registered {offsets[-1]} updates")
        inputs["shorter"] = (f"262x16shortermean-u{offsets[-1]}", _standalone(recipient, run, offsets))
    draws, manifests = {}, {}
    for key, (stem, paths) in inputs.items():
        means.read(key, f"{stem}-a.jsonl", paths)
        # PanelMeans checks identity across sources. Also bind each shared
        # checkpoint across the two overlapping ordinary windows.
        _identity(root / f"cg169-{book}-{recipient}-{stem}-a.jsonl", paths, manifests)
        draws[key] = np.stack([means.draws[key][book], means.draws[key][code]])
    previous, ordinary, cut = draws["previous"], draws["ordinary"], draws["cut"]
    verification = None
    if verify_shorter:
        sources = tuple(manifests[path] for path in inputs["shorter"][1])
        verification = _verify(draws, steps, fraction, SHORTER_CONTROLS[recipient, arm][1], sources)
    return Result(
        recipient,
        pilot,
        arm,
        costs,
        saves[-5:-1],
        window,
        equivalent,
        means.checkpoints,
        {tag: p.sha256 for tag, p in panels.items()},
        {"book": means.documents[book], "code": means.documents[code]},
        exclude_overlap,
        _report(previous),
        _report(ordinary),
        _report(cut),
        _compare(previous, ordinary, cut, steps, costs, log=True),
        _compare(previous, ordinary, cut, steps, costs, log=False),
        verification,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--recipient", choices=GRID, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--costs", nargs=3, type=float, required=True, metavar=("PREVIOUS_ORDINARY", "ORDINARY", "CUT"))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify-shorter", action="store_true")
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        args.arm,
        Costs(*args.costs),
        pilot=args.pilot,
        exclude_overlap=args.exclude_overlap,
        verify_shorter=args.verify_shorter,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
