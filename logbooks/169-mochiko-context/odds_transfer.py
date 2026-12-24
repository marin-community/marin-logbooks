# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast paired changes in Harrier long-document odds during direct 4K to 65K training.

    uv run python -m logbooks.169-mochiko-context.odds_transfer \
        --root scratch/scores --development /tmp/m169-eval65-v1.jsonl.gz \
        --books /tmp/m169-crossbooks65-v1.jsonl.gz --code /tmp/m169-project65-v1.jsonl.gz \
        --recipient d1536 --targets 128 256

Freeze the JSON lines before adding --verify 128 256. To reveal only the
8x treatment against 16x, add --verify-arm 8. Forecasts read smaller widths
only. The 384 and 1024 saves at d1024 and d1536 are donor-only.
Use --above to compare 32x against 16x. Its d2048 targets are 512 and 1024.
Use --anchored instead to forecast anchored minus growing attention, both
at 16x, on the original target grid. This compares training and scoring
recipes jointly. For the smallest donor's paired effects without forecasts
use --anchored --recipient d768 --verify 8 32 64 128 256.

Compare 4x and 8x with 16x on the same documents at growing attention.
Fraction averages paired changes interpolated in log updates at equal
fractions of 4K training. Fraction_nearest uses the largest supported
donor. Raw uses donors with an equal-step observation. Zero assumes no
treatment effect. The primary domain is book_code, with bytes pooled
within domain and equal weight across domains. Forecast errors subtract
actuals. The joint error is the maximum absolute 4K, full and G4 error.

Choose the lowest predicted full BPB with 4K cost and G4 loss each at
most .0005, breaking ties toward 16x, then 8x. Resample paired documents
to measure selection stability. Evaluate the fixed point choice on those
same draws. Report full BPB regret only for feasible choices on a complete
grid. Signed gaps to each draw's best feasible loss may be negative for
infeasible choices. Partial verification leaves the optimum and gaps null.
"""

import argparse
import json
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .analysis import RESAMPLES, SEED, Estimate, _check_corpus, _check_match, _draws, _estimate, _select
from .budget_decision import TOLERANCE
from .direct_transfer import ATTENTION, DOMAINS, Panel
from .fresh_transfer import BOOKS_HASH, CODE_HASH
from .history_ensemble import _losses
from .horizon import _chain, _handoff
from .long_transfer import DEVELOPMENT_HASH, EXTENSIONS, PARENTS
from .long_transfer import _path as _control_path
from .matched_exposure import _interpolate
from .normalized_transfer import METRICS, RUNS, _point
from .policy_comparison import _identity

WEIGHTS = (16, 8, 4)
ABOVE = (16, 32)
RAMPS = ("growing", "anchored")
ANCHORED = ("ctx65k", 1.3, 4608, 0.17105210486051683, 1.0, 0.0, 0.0, None)
type Arm = int | Literal["growing", "anchored"]
SMALL = (8, 32, 64, 128, 256)
TARGETS = {"d1024": SMALL, "d1536": (128, 256, 512, 768), "d2048": (512, 1024, 1850, 2048)}
ABOVE_TARGETS = TARGETS | {"d2048": (512, 1024)}
SAVES = {"d768": SMALL, "d1024": (*SMALL, 384), "d1536": (*TARGETS["d1536"], 1024)}
PILOTS: dict[tuple[str, Arm], str] = {
    ("d768", 4): "cg169-d768-65k-x4-256-direct4k-growing-51b941fa",
    ("d768", 8): "cg169-d768-65k-x8-256-direct4k-growing-d08783fd",
    ("d768", 32): "cg169-d768-65k-x32-256-direct4k-growing-fc77569f",
    ("d1024", 4): "cg169-d1024-65k-x4-384-direct4k-growing-593fc808",
    ("d1024", 8): "cg169-d1024-65k-x8-384-direct4k-growing-0b945e4e",
    ("d1024", 32): "cg169-d1024-65k-x32-384-direct4k-growing-c91d6455",
    ("d1536", 4): "cg169-d1536-65k-x4-1024-direct4k-growing-n4cp4-286a4a74",
    ("d1536", 8): "cg169-d1536-65k-x8-1024-direct4k-growing-n4cp4-6b7ba32f",
    ("d1536", 32): "cg169-d1536-65k-x32-1024-direct4k-growing-n4cp4-30edcb34",
    ("d2048", 4): "cg169-d2048-65k-x4-2048-direct4k-growing-gb200-a8f693b2",
    ("d2048", 8): "cg169-d2048-65k-x8-2048-direct4k-growing-gb200-8008b133",
    ("d2048", 32): "cg169-d2048-65k-x32-1024-direct4k-growing-gb200-9eb30c4e",
    ("d768", "anchored"): "cg169-d768-65k-x16-256-direct4k-anchored-fff6175f",
    ("d1024", "anchored"): "cg169-d1024-65k-x16-384-direct4k-anchored-6f26ec80",
    ("d1536", "anchored"): "cg169-d1536-65k-x16-1024-direct4k-anchored-n4cp4-151bcea4",
    ("d2048", "anchored"): "cg169-d2048-65k-x16-2048-direct4k-anchored-gb200-ac3bae73",
}
type Plan = dict[tuple[str, Arm], set[int]]
type Effects = dict[Arm, np.ndarray]
type Curve = dict[tuple[str, int], Effects]


@dataclass(frozen=True)
class Forecast:
    donor_updates: dict[str, float]
    delta: dict[Arm, dict[str, float]]
    error: dict[Arm, dict[str, Estimate]]
    max_absolute_error: dict[Arm, Estimate]
    minus_zero_max_error: dict[Arm, Estimate]


@dataclass(frozen=True)
class Decision:
    weight: Arm
    selection_fraction: dict[Arm, float]
    feasible: bool | None
    feasible_fraction: float | None
    regret: float | None
    signed_full_gap: Estimate | None


@dataclass(frozen=True)
class Result:
    panel: str
    domain: str
    recipient: str
    target: int
    forecasts: dict[str, Forecast]
    actual: dict[Arm, dict[str, Estimate]]
    optimal_weight: Arm | None
    decisions: dict[str, Decision]


def _support(recipient: str, t: int) -> dict[str, dict[str, float]]:
    fraction, raw = {}, {}
    for size, saves in SAVES.items():
        if size == recipient:
            break
        u = t * _handoff(size, "ctx16k") / _handoff(recipient, "ctx16k")
        if saves[0] <= u <= saves[-1]:
            fraction[size] = u
        if t in saves:
            raw[size] = float(t)
    methods = {}
    if fraction:
        nearest = next(reversed(fraction))
        methods.update(fraction=fraction, fraction_nearest={nearest: fraction[nearest]})
    if raw:
        methods["raw"] = raw
    return methods


def _bracket(size: str, at: float) -> tuple[int, ...]:
    steps = SAVES[size]
    i = bisect_left(steps, at)
    return (steps[i],) if steps[i] == at else steps[i - 1 : i + 1]


def _path(root: Path, tag: str, size: str, weight: Arm, t: int) -> Path:
    if weight in (16, "growing"):
        return _control_path(root, tag, size, t)
    prefix = tag if tag == "p65" else f"l{tag}"
    recipe = "16a" if weight == "anchored" else f"{weight}g"
    return root / f"cg169-{prefix}-{size}-65x{recipe}d4k-u{t}-a.jsonl"


def _read(root: Path, panel: Panel, tag: str, sources: tuple[str, ...], plan: Plan, reference: Arm) -> dict[str, Curve]:
    files = defaultdict(dict)
    for (size, weight), updates in plan.items():
        steps = sorted(updates)
        paths = [_path(root, tag, size, weight, t) for t in steps]
        run = _chain(paths, steps, PARENTS)
        expected = RUNS[size] if weight == reference else PILOTS[size, weight]
        if (size, weight, steps[-1]) == ("d1536", reference, 1024):
            expected = EXTENSIONS[size]
        attention = ANCHORED if weight == "anchored" else ATTENTION
        if run.name != expected or run.attention != attention or run.location[1] != "2026.12.23":
            raise ValueError(f"Unexpected direct pilot or attention for {size} arm {weight} in {tag}")
        for t, path in zip(steps, paths, strict=True):
            scores = _select(path, ("4k",), sources)
            if path.name.endswith("-tok.jsonl"):
                _identity(path)
                _losses(path, scores)
            files[size, t][weight] = scores

    base = next(iter(files.values()))[reference]
    if next(iter(base.values())).dataset_hash != panel.sha256:
        raise ValueError(f"Unexpected panel digest in {tag}")
    _check_corpus(panel.corpus, base, ("4k",), sources, 0)
    curves = {source: {} for source in sources}
    for key, arms in files.items():
        for scores in arms.values():
            _check_match(base, scores)
            if any(row.n_tokens != base[k].n_tokens for k, row in scores.items()):
                raise ValueError(f"Changed token counts in {tag}")
        for source in sources:
            rows = [row for (s, _, cap), row in sorted(base.items()) if s == source and cap == "4k"]
            pairs = _draws(rows, list(arms.values()), RESAMPLES, SEED + (tag != "p65"))["micro"]
            short, full = pairs[:, ::2], pairs[:, 1::2]
            values = np.stack([short, full, short - full], axis=-1)
            baseline = values[:, list(arms).index(reference)]
            curves[source][key] = {w: y - baseline for w, y in zip(arms, values.swapaxes(0, 1), strict=True)}
    return curves


def _transfer(curve: Curve, donors: dict[str, float], weights: tuple[Arm, ...]) -> Effects:
    samples = []
    for size, at in donors.items():
        steps = _bracket(size, at)
        values = np.stack([np.stack([curve[size, t][w] for w in weights], axis=1) for t in steps], axis=1)
        if len(steps) == 1:
            samples.append(values[:, 0])
        else:
            samples.append(_interpolate({t: float(t) for t in steps}, at, values))
    return dict(zip(weights, np.mean(samples, axis=0).swapaxes(0, 1), strict=True))


def _eligible(y: np.ndarray) -> np.ndarray:
    return (y[:, 0] <= TOLERANCE) & (y[:, 2] >= -TOLERANCE)


def _optimum(effects: Effects, weights: tuple[Arm, ...]) -> tuple[np.ndarray, np.ndarray]:
    # argmin picks the first tie. The zero 16x reference is always feasible.
    loss = np.stack([np.where(_eligible(effects[w]), effects[w][:, 1], np.inf) for w in weights], axis=1)
    return np.array(weights)[loss.argmin(axis=1)], loss.min(axis=1)


def _estimates(y: np.ndarray) -> dict[str, Estimate]:
    return {k: _estimate(x) for k, x in zip(METRICS, y.T, strict=True)}


def _report(
    panel: str,
    domain: str,
    size: str,
    t: int,
    curve: Curve,
    support: dict[str, dict[str, float]],
    weights: tuple[Arm, ...],
) -> Result:
    actual = curve.get((size, t), {})
    observed = {w: y for w, y in actual.items() if w != weights[0]}
    zero_error = {w: abs(y).max(axis=1) for w, y in observed.items()}
    predictions = {method: _transfer(curve, window, weights) for method, window in support.items()}
    predictions["zero"] = {w: np.zeros_like(next(iter(curve.values()))[weights[0]]) for w in weights}
    forecasts = {}
    choices = {}
    for method, effects in predictions.items():
        choices[method], _ = _optimum(effects, weights)
        errors = {w: effects[w] - y for w, y in observed.items()}
        worst = {w: abs(y).max(axis=1) for w, y in errors.items()}
        forecasts[method] = Forecast(
            support.get(method, {}),
            {w: _point(effects[w]) for w in sorted(weights[1:])},
            {w: _estimates(y) for w, y in errors.items()},
            {w: _estimate(y) for w, y in worst.items()},
            {w: _estimate(y - zero_error[w]) for w, y in worst.items()},
        )
    best = optimum = None
    if len(actual) == len(weights):
        oracle, best = _optimum(actual, weights)
        optimum = oracle[0].item()
    decisions = {}
    for w in (weights[1], weights[0]):
        choices[f"fixed_{w}"] = np.full_like(choices["zero"], w)
    for method, selections in choices.items():
        weight = selections[0].item()
        eligible = _eligible(actual[weight]) if weight in actual else None
        feasible = bool(eligible[0]) if eligible is not None else None
        gap = _estimate(actual[weight][:, 1] - best) if best is not None else None
        decisions[method] = Decision(
            weight,
            {w: float(np.mean(selections[1:] == w)) for w in weights},
            feasible,
            float(eligible[1:].mean()) if eligible is not None else None,
            gap.value if gap is not None and feasible else None,
            gap,
        )
    return Result(panel, domain, size, t, forecasts, {w: _estimates(y) for w, y in observed.items()}, optimum, decisions)


def fit(
    root: Path,
    development: Panel,
    books: Panel,
    code: Panel,
    recipient: str,
    *,
    targets: tuple[int, ...] = (),
    verify: tuple[int, ...] = (),
    verify_arm: int | None = None,
    above: bool = False,
    anchored: bool = False,
) -> Iterator[Result]:
    """Transfer smaller-width contrasts with optional single-arm verification."""
    if anchored and above:
        raise ValueError("Use either --anchored or --above")
    weights = RAMPS if anchored else ABOVE if above else WEIGHTS
    if recipient == "d768":
        if not anchored or not verify or (targets and set(targets) != set(verify)):
            raise ValueError("d768 has no smaller donors. Use --anchored and --verify for observed effects only")
        allowed = SMALL
        targets = verify
    else:
        allowed = (ABOVE_TARGETS if above else TARGETS)[recipient]
    targets = targets or allowed
    if not set(verify) <= set(targets) <= set(allowed):
        raise ValueError("Use registered targets and verify only requested targets")
    if verify_arm is not None and (verify_arm not in weights[1:] or not verify):
        raise ValueError(f"--verify-arm requires --verify and a treatment from {weights[1:]}")
    windows = {t: _support(recipient, t) for t in targets}
    plan = defaultdict(set)
    for methods in windows.values():
        for donors in methods.values():
            for size, at in donors.items():
                for weight in weights:
                    plan[size, weight].update(_bracket(size, at))
    if verify:
        for weight in (weights if verify_arm is None else (weights[0], verify_arm)):
            plan[recipient, weight].update(verify)

    panels = {
        "development": _read(root, development, "p65", DOMAINS, plan, weights[0]),
        "fresh": {
            **_read(root, books, "crossbooks65", ("book",), plan, weights[0]),
            **_read(root, code, "project65", ("code",), plan, weights[0]),
        },
    }
    for panel, curves in panels.items():
        curves["book_code"] = {
            key: {w: (y + curves["code"][key][w]) / 2 for w, y in effects.items()}
            for key, effects in curves["book"].items()
        }
        for domain, curve in curves.items():
            for t, support in windows.items():
                yield _report(panel, domain, recipient, t, curve, support, weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--books", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--recipient", required=True, choices=("d768", *TARGETS))
    parser.add_argument("--targets", nargs="+", type=int, default=())
    parser.add_argument("--verify", nargs="+", type=int, default=())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--above", action="store_true", help="Compare 32x to the same 16x reference.")
    mode.add_argument("--anchored", action="store_true", help="Compare anchored to growing, both at 16x.")
    parser.add_argument("--verify-arm", type=int, choices=(4, 8, 32))
    args = parser.parse_args()
    for row in fit(
        args.root,
        Panel(args.development, DEVELOPMENT_HASH),
        Panel(args.books, BOOKS_HASH),
        Panel(args.code, CODE_HASH),
        args.recipient,
        targets=tuple(args.targets),
        verify=tuple(args.verify),
        verify_arm=args.verify_arm,
        above=args.above,
        anchored=args.anchored,
    ):
        record = asdict(row)
        if args.anchored:
            record.update(reference="growing", long_weight=16, optimal_attention=record.pop("optimal_weight"))
            for decision in record["decisions"].values():
                decision["attention"] = decision.pop("weight")
        print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
