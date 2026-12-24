# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Predict a switch between 65K and 262K at half the training budget.

    uv run python -m logbooks.169-mochiko-context.split_effect \
        --panel cross --recipient d768 --target 64 --mean

Only --verify reads the forecast target. --mean adds a separate comparison of
four-save means. The split mean uses only saves in the second phase. At
target 64 its donors fall near cumulative budgets 36/40/48/64, compared
with 8/16/32/64 for both controls. The mean comparison therefore includes
the change in averaging window. Use --aligned instead to average the first
three matched 65K saves with the split endpoint. This reports raw and aligned
comparisons. For --aligned, split_mean_window gives absolute step numbers
across both phases. For --mean it gives offsets within the second phase.

At budget 64, --reverse predicts the 262K-first split by copying the measured
65K-first change for the same raw, mean or aligned method. The aligned
reverse mean combines direct 262K updates 8/16/32 and the final 65K save.
Add --verify to read reverse scores and test the paired effect of order.

Forecasts and errors use the matched 65K arm as the reference. The midpoint
predicts half the difference between full 262K and matched 65K at each cap.
Errors subtract the observed split change. The maximum spans all reported
caps, G4 and G64 within each draw. Negative maximum-error gaps favor the
primary forecast (forward with --reverse, otherwise midpoint).

Intervals resample documents jointly within each source. book_code weights
sources equally. A joint pass requires lower full BPB, higher G64 and at most
.0005 higher BPB at 4K, 64K and, where measured, 16K. Analytic FLOPs cover
additional training after the shared 65K parent.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_65K, LCE_262K

from .analysis import Estimate, _estimate
from .budget_decision import TOLERANCE
from .contrast_effect import Joint
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .matched_continuation import DIRECT_65K, MATCHED_PILOTS, handoff_step, offsets
from .mean_262 import WINDOWS
from .opportunity_262 import _flops_per_update
from .paired_control import Trajectory, _read
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .split_plan import REVERSE_HANDOFF, REVERSE_PILOTS, SPLIT_PILOTS, reverse_offsets
from .temporal_mean import aligned_reverse_steps, aligned_split_steps

type Metrics = dict[str, Estimate]


@dataclass(frozen=True)
class Comparison:
    levels: dict[str, Metrics]
    forecast: dict[str, Metrics]
    split_minus_matched: Metrics | None
    split_minus_full: Metrics | None
    error: dict[str, Metrics]
    max_absolute_error: dict[str, Estimate]
    midpoint_minus_hold_max_error: dict[str, Estimate]
    joint: dict[str, Joint]


@dataclass(frozen=True)
class ReverseComparison:
    levels: dict[str, Metrics]
    forecast: dict[str, Metrics]
    reverse_minus_forward: Metrics | None
    reverse_minus_matched: Metrics | None
    reverse_minus_full: Metrics | None
    reverse_minus_midpoint: Metrics | None
    error: dict[str, Metrics]
    max_absolute_error: dict[str, Estimate]
    forward_minus_baseline_max_error: dict[str, Estimate]
    joint: dict[str, Joint]


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    matched_updates: int
    split_65k_updates: int
    split_262k_updates: int
    full_flops: int
    matched_flops: int
    split_flops: int
    split_over_full_flops: float
    split_over_matched_flops: float
    mean_window: tuple[int, ...]
    matched_mean_window: tuple[int, ...]
    split_mean_window: tuple[int, ...]
    handoff_checkpoint: str
    checkpoints: dict[str, str]
    panels: dict[str, str]
    documents: dict[str, int]
    by_source: dict[str, dict[str, Comparison | ReverseComparison]]


def _comparison(
    metrics: tuple[str, ...],
    full: np.ndarray,
    matched: np.ndarray,
    split: np.ndarray | None,
    *,
    forward: np.ndarray | None = None,
) -> Comparison | ReverseComparison:
    def summarize(values: np.ndarray) -> Metrics:
        return {name: _estimate(x) for name, x in zip(metrics, values.T, strict=True)}

    def joint(values: np.ndarray) -> Joint:
        delta = dict(zip(metrics, values.T, strict=True))
        passed = (delta["full"] < 0) & (delta["G64"] > 0)
        for cap in ("4k", "16k", "64k"):
            if cap in delta:
                passed &= delta[cap] <= TOLERANCE
        return Joint(bool(passed[0]), float(passed[1:].mean()))

    levels = {"full": summarize(full), "matched": summarize(matched)}
    change = full - matched
    midpoint = change / 2
    predictions = {"midpoint": midpoint, "hold_matched": np.zeros_like(change), "hold_full": change}
    passes = {"forecast_minus_matched": joint(midpoint), "forecast_minus_full": joint(-midpoint)}
    primary, arm = "midpoint", "split"
    if forward is not None:
        primary, arm = "forward", "reverse"
        levels["forward"] = summarize(forward)
        predictions["forward"] = forward - matched
        passes = {"forecast_minus_matched": joint(forward - matched), "forecast_minus_full": joint(forward - full)}
    errors = {}
    effects = {}
    if split is not None:
        levels[arm] = summarize(split)
        actual = split - matched
        effects = {"matched": actual, "full": split - full}
        if forward is not None:
            effects.update(forward=split - forward, midpoint=actual - midpoint)
        passes.update({f"{arm}_minus_{name}": joint(x) for name, x in effects.items()})
        errors = {name: y - actual for name, y in predictions.items()}
    worst = {name: abs(x).max(axis=1) for name, x in errors.items()}
    gaps = {name: _estimate(worst[primary] - x) for name, x in worst.items() if name != primary}
    forecast = {name: summarize(x) for name, x in predictions.items()}
    observed = {name: summarize(x) for name, x in effects.items()}
    error = {name: summarize(x) for name, x in errors.items()}
    maximum = {name: _estimate(x) for name, x in worst.items()}
    if forward is not None:
        return ReverseComparison(
            levels,
            forecast,
            observed.get("forward"),
            observed.get("matched"),
            observed.get("full"),
            observed.get("midpoint"),
            error,
            maximum,
            gaps,
            passes,
        )
    return Comparison(levels, forecast, observed.get("matched"), observed.get("full"), error, maximum, gaps, passes)


def compare(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    target: int,
    *,
    mean: bool = False,
    aligned: bool = False,
    reverse: bool = False,
    verify: bool = False,
) -> Result:
    """Forecast the mixed-duration run and optionally score it on the identical paired documents."""
    if mean and aligned:
        raise ValueError("Choose either --mean or --aligned")
    trial = recipient, target
    if trial not in SPLIT_PILOTS or target not in (64, 128):
        raise ValueError("Select a registered split at 64 or 128 updates")
    if reverse and (target != 2 * REVERSE_HANDOFF or recipient not in REVERSE_PILOTS):
        raise ValueError("Reverse splits require a registered 64-update budget")
    if not any(panels.keys() == set(group) for group in GROUPS.values()):
        raise ValueError("Select one complete panel")
    full = WINDOWS[trial]
    matched = offsets(recipient)[:4] if target == 64 else offsets(recipient)[1:]
    start = handoff_step(recipient, target // 2)
    switch = start - DIRECT_65K[recipient][1]
    short, long = (_flops_per_update(recipient, phase) for phase in (LCE_65K, LCE_262K))
    for t, u in zip(full, matched, strict=True):
        if 2 * abs(u * short - t * long) > short:
            raise ValueError(f"65K update {u} is not the nearest FLOP match for 262K update {t}")
    if switch != matched[-2]:
        raise ValueError("Split must switch at the nearest half-budget 65K save")
    split_flops = switch * short + target // 2 * long
    averaged = mean or aligned
    if not averaged:
        full, matched = full[-1:], matched[-1:]
    split = aligned_split_steps(recipient, target) if aligned else tuple(t // 2 for t in full)
    additional = []
    suffix = "alignedmean" if aligned else "mean"
    handoff = _checkpoint(f"grug/{MATCHED_PILOTS[recipient]}", start)
    if verify or reverse:
        steps = split if aligned else tuple(start + t for t in split)
        additional.append(Trajectory("split", "262x16split", SPLIT_PILOTS[trial], steps, suffix))
    if reverse:
        reverse_start = DIRECT_65K[recipient][1] + REVERSE_HANDOFF
        handoff = _checkpoint(f"grug/{PILOTS[recipient]}", reverse_start)
        split = aligned_reverse_steps(recipient) if aligned else reverse_offsets(recipient)
        steps = split if aligned else tuple(reverse_start + t for t in split)
        if steps[-1] != start + target // 2:
            raise ValueError("Both split orders must use the same 65K and 262K updates")
        if verify:
            additional.append(
                Trajectory(
                    "reverse", "262x16reverse", REVERSE_PILOTS[recipient], steps if averaged else steps[-1:], suffix
                )
            )

    checkpoints, documents, draws = {}, {}, {}
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        identity, documents[source], draws[source] = _read(
            root, tag, panel, recipient, full, matched, include_parent=False, additional=tuple(additional)
        )
        if checkpoints and checkpoints != identity:
            raise ValueError("Different checkpoints or mean metadata across sources")
        checkpoints = identity
    if "code" in draws:
        draws["book_code"] = {k: (v + draws["code"][k]) / 2 for k, v in draws["book"].items()}
    caps = DEFAULT_CAPS if "b262" in panels else HISTORY_GRID
    metrics = (*caps, "G4", "G64")
    candidate = "reverse" if reverse else "split"
    by_source = {
        source: {
            ("aligned" if aligned and method == "mean" else method): _comparison(
                metrics,
                arms[f"{method}_full"],
                arms[f"{method}_matched"],
                arms.get(f"{method}_{candidate}"),
                forward=arms[f"{method}_split"] if reverse else None,
            )
            for method in (("raw", "mean") if averaged else ("raw",))
        }
        for source, arms in draws.items()
    }
    return Result(
        recipient,
        target,
        matched[-1],
        switch,
        target // 2,
        target * long,
        matched[-1] * short,
        split_flops,
        split_flops / (target * long),
        split_flops / (matched[-1] * short),
        full if averaged else (),
        matched if averaged else (),
        split if averaged else (),
        handoff,
        checkpoints,
        {tag: panel.sha256 for tag, panel in panels.items()},
        documents,
        by_source,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=GROUPS, required=True)
    parser.add_argument("--recipient", choices=MATCHED_PILOTS, required=True)
    parser.add_argument("--target", type=int, choices=(64, 128), required=True)
    averaging = parser.add_mutually_exclusive_group()
    averaging.add_argument("--mean", action="store_true")
    averaging.add_argument("--aligned", action="store_true")
    parser.add_argument("--reverse", action="store_true", help="Predict 262K first, using the measured forward split")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    panels = {}
    for tag in GROUPS[args.panel]:
        name = "longbooks262" if tag == "b262" else tag
        panels[tag] = Panel(args.corpus_dir / f"m169-{name}-v1.jsonl.gz", PANELS[tag][1])
    result = compare(
        args.root,
        panels,
        args.recipient,
        args.target,
        mean=args.mean,
        aligned=args.aligned,
        reverse=args.reverse,
        verify=args.verify,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
