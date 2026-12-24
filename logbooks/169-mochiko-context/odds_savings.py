# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Choose a direct D2048 16x training budget against unseen 8x and 4x endpoints.

    uv run python -m logbooks.169-mochiko-context.odds_savings --development-only

Drop --development-only to evaluate the same development choices on fresh
documents. Repeat --verify-arm 8 or --verify-arm 4 to reveal only those
references. One JSON line per reference. Selection uses the earliest saved
16x endpoint costing at most .0005 extra 4K and full BPB and losing at most
.0005 G4. Differences are 16x minus reference, including G4. No feasible
stop means keeping the original reference at 2048 updates.

Only donor treatment effects interpolate, as in odds_transfer. The zero rule
predicts the same performance as 16x at 2048. Pool bytes within each source,
then weight book and code equally. Joint pass fractions resample paired
documents at fixed stops. Selection fractions reselect on each development
draw. Verification reports hindsight optima separately from the fixed choice.

Ratios divide the reference token count by the chosen count. These are recipe
costs for a future run. They exclude donor, control and evaluation spending.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import odds_transfer as odds
from .analysis import RESAMPLES, SEED, Estimate, _check_match, _draws, _select
from .budget_decision import SIGNS, TOLERANCE
from .direct_transfer import DOMAINS, Panel
from .fresh_transfer import BOOKS_HASH, CODE_HASH
from .history_ensemble import _losses
from .horizon import _chain
from .long_transfer import DEVELOPMENT_HASH, PARENTS
from .normalized_transfer import RUNS
from .policy_comparison import _identity

SIZE = "d2048"
STOPS = (512, 768, 1024, 1536, 1850, 2048)
END = STOPS[-1]
REFERENCES = (8, 4)


@dataclass(frozen=True)
class Stop:
    difference: dict[str, Estimate]
    passed: bool
    joint_pass_fraction: float


@dataclass(frozen=True)
class Comparison:
    reference: dict[str, Estimate]
    reference_minus_16x_at_2048: dict[str, Estimate]
    stops: dict[int, Stop]


@dataclass(frozen=True)
class Choice:
    # None retains the 8x or 4x reference. 2048 selects the full-budget 16x run.
    update_16x: int | None
    token_ratio: float
    fraction_saved: float
    selection_fraction: dict[str, float]


@dataclass(frozen=True)
class Forecast:
    choice: Choice
    panels: dict[str, Comparison]


@dataclass(frozen=True)
class Realized:
    passed: bool | None
    joint_pass_fraction: float | None
    token_ratio: float | None
    fraction_saved: float | None


@dataclass(frozen=True)
class Verification:
    actual: Comparison
    oracle: Choice
    fixed_decisions: dict[str, Realized]


@dataclass(frozen=True)
class Result:
    reference_arm: int
    donor_updates: dict[str, float]
    forecasts: dict[str, Forecast]
    verified: dict[str, Verification]


def _controls(root: Path, tag: str, sources: tuple[str, ...]) -> dict[str, np.ndarray]:
    paths = []
    for t in STOPS:
        if tag != "p65" and t in (768, 1536):
            paths.append(root / f"cg169-l{tag}-{SIZE}-65x16gd4k-u{t}-a.jsonl")
        else:
            paths.append(odds._path(root, tag, SIZE, 16, t))
    run = _chain(paths, list(STOPS), PARENTS)
    if run.name != RUNS[SIZE] or run.attention != odds.ATTENTION or run.location[1] != "2026.12.23":
        raise ValueError(f"Unexpected 16x trajectory in {tag}")
    # odds._read pairs the terminal control with all donors and revealed arms.
    files = [_select(path, ("4k",), sources) for path in paths]
    base = files[-1]
    for path, scores in zip(paths, files, strict=True):
        _check_match(base, scores)
        if any(row.n_tokens != base[k].n_tokens for k, row in scores.items()):
            raise ValueError(f"Changed token counts in {path}")
        if path.name.endswith("-tok.jsonl"):
            _identity(path)
            _losses(path, scores)
    controls = {}
    for source in sources:
        rows = [row for (s, _, cap), row in sorted(base.items()) if s == source and cap == "4k"]
        pairs = _draws(rows, files, RESAMPLES, SEED + (tag != "p65"))["micro"]
        short, full = pairs[:, ::2], pairs[:, 1::2]
        controls[source] = np.stack([short, full, short - full], axis=-1)
    return controls


@dataclass(frozen=True)
class Grid:
    controls: np.ndarray
    fraction: odds.Effects
    actual: odds.Effects


def _grid(
    root: Path, panels: list[tuple[Panel, str, tuple[str, ...]]], plan: odds.Plan, donors: dict[str, float]
) -> Grid:
    curves, controls = {}, {}
    for panel, tag, sources in panels:
        curves.update(odds._read(root, panel, tag, sources, plan, 16))
        controls.update(_controls(root, tag, sources))
    pooled = {
        key: {w: (value + curves["code"][key][w]) / 2 for w, value in arms.items()}
        for key, arms in curves["book"].items()
    }
    return Grid(
        (controls["book"] + controls["code"]) / 2,
        odds._transfer(pooled, donors, odds.WEIGHTS),
        pooled[SIZE, END],
    )


def _compare(controls: np.ndarray, effect: np.ndarray) -> tuple[Comparison, Choice]:
    reference = controls[:, -1] + effect
    differences = controls - reference[:, None, :]
    passed = (differences * SIGNS <= TOLERANCE).all(axis=-1)
    stops = {
        t: Stop(odds._estimates(differences[:, i]), bool(passed[0, i]), float(passed[1:, i].mean()))
        for i, t in enumerate(STOPS)
    }
    # An explicit final column distinguishes keeping the reference from 16x at 2048.
    indices = np.column_stack((passed, np.ones(len(passed), dtype=bool))).argmax(axis=1)
    selected = (*STOPS, None)[indices[0]]
    used = selected or END
    frequencies = {str(t): float((indices[1:] == i).mean()) for i, t in enumerate((*STOPS, "keep_reference"))}
    result = Comparison(odds._estimates(reference), odds._estimates(effect), stops)
    return result, Choice(selected, END / used, 1 - used / END, frequencies)


def _realized(choice: Choice, actual: Comparison) -> Realized:
    if choice.update_16x is None:
        return Realized(None, None, None, None)
    stop = actual.stops[choice.update_16x]
    return Realized(
        stop.passed,
        stop.joint_pass_fraction,
        choice.token_ratio if stop.passed else None,
        choice.fraction_saved if stop.passed else None,
    )


def fit(
    root: Path,
    development: Panel,
    books: Panel | None = None,
    code: Panel | None = None,
    *,
    verify_arms: tuple[int, ...] = (),
) -> Iterator[Result]:
    """Choose on development only, independently revealing the requested reference arms."""
    if (books is None) != (code is None):
        raise ValueError("Supply both fresh panels or neither")
    if not set(verify_arms) <= set(REFERENCES):
        raise ValueError("Only 8x and 4x references can be revealed")
    donors = odds._support(SIZE, END)["fraction"]
    plan: odds.Plan = {(size, w): set(odds._bracket(size, at)) for size, at in donors.items() for w in odds.WEIGHTS}
    plan[SIZE, 16] = {END}
    for w in REFERENCES:
        if w in verify_arms:
            plan[SIZE, w] = {END}
    grids = {"development": _grid(root, [(development, "p65", DOMAINS)], plan, donors)}
    if books is not None and code is not None:
        grids["fresh"] = _grid(root, [(books, "crossbooks65", ("book",)), (code, "project65", ("code",))], plan, donors)

    for arm in REFERENCES:
        forecasts, verified = {}, {}
        for method in ("fraction", "zero"):
            comparisons = {}
            for panel, grid in grids.items():
                effect = grid.fraction[arm] if method == "fraction" else np.zeros_like(grid.fraction[arm])
                comparisons[panel] = _compare(grid.controls, effect)
            forecasts[method] = Forecast(comparisons["development"][1], {k: c[0] for k, c in comparisons.items()})
        if arm in verify_arms:
            for panel, grid in grids.items():
                actual, oracle = _compare(grid.controls, grid.actual[arm])
                fixed = {method: _realized(f.choice, actual) for method, f in forecasts.items()}
                verified[panel] = Verification(actual, oracle, fixed)
        yield Result(arm, donors, forecasts, verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--development", type=Path, default=Path("/tmp/m169-eval65-v1.jsonl.gz"))
    parser.add_argument("--books", type=Path, default=Path("/tmp/m169-crossbooks65-v1.jsonl.gz"))
    parser.add_argument("--code", type=Path, default=Path("/tmp/m169-project65-v1.jsonl.gz"))
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--verify-arm", type=int, choices=REFERENCES, action="append", default=[])
    args = parser.parse_args()
    panels = () if args.development_only else (Panel(args.books, BOOKS_HASH), Panel(args.code, CODE_HASH))
    for result in fit(args.root, Panel(args.development, DEVELOPMENT_HASH), *panels, verify_arms=tuple(args.verify_arm)):
        print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
