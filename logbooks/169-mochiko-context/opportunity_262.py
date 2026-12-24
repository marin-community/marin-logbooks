# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare switching to 262K with continuing at 65K for a matched budget.

    uv run python -m logbooks.169-mochiko-context.opportunity_262 \
        --root scratch/scores --corpus /tmp/m169-longbooks262-v1.jsonl.gz \
        --recipient d1536 --target 754

Score one specified 262K endpoint on the original 24 books. Every score,
including continued 65K training, uses 262K inference with inherited
attention. Observed keys and brackets are extra 65K updates from the
direct parent. For a lower bound of zero use change_262k. Equal-budget
values use linear interpolation in updates unless measured exactly.
By default match tokens and show a separate d2048 +512 sensitivity.

Use --match-flops for Grug's analytic training work. A target beyond
the registered 65K trajectory returns status "unavailable". Alternatively,
--equivalent-65k-updates U accepts a positive, fractional number of extra
65K updates obtained independently by matching measured GPU hours. Use
the same timing convention across arms and record it with U. The caller
supplies this conversion, including any restart and retry costs. Both
cost modes require just the bracketing saves and reject extrapolation.

Changes subtract the initial parent. Contrasts subtract continued 65K
from the 262K endpoint. Negative contrasts favor 262K for BPB and positive
ones favor 262K for gain. Paired 95% intervals resample books, excluding
interpolation and training uncertainty. Matching nominal input tokens
leaves differences in attention cost, the reshuffled data stream and
the length of the linear learning-rate decay.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_65K, LCE_262K, LCEPhase, lce_continuation, lce_model
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import LadderSchedule, ladder_schedule
from experiments.grug.moe_hero_ep.mochiko import Layout
from experiments.grug.moe_hero_ep.train import _compute_flops

from .analysis import Estimate, attention_settings
from .direct_262 import METRICS, PILOTS, _path, _summary
from .direct_262 import SAVES as COST_TARGETS
from .direct_transfer import Panel
from .horizon import PILOT
from .long_books import ORIGINAL_PANEL
from .long_transfer import EXTENSIONS
from .long_transfer import TARGETS as LATE_SAVES
from .matched_exposure import INHERITED, _samples
from .train import D2048_65K_VERSION, DIRECT_65K, PUBLISHED_PREFIX, _extension_layout

TARGETS = {"d768": (95,), "d1024": (254,), "d1536": (128, 754), "d2048": (128,)}
DIRECT_SAVES = {"d768": (384,), "d1024": (768,), "d1536": (1792, 2048, 2304, 2560), "d2048": (4352, 4608)}
COST_SAVES = DIRECT_SAVES | {"d768": (384, 512, 768), "d1024": (768, 896, 1024), "d2048": LATE_SAVES["d2048"]}


@dataclass(frozen=True)
class Budget:
    origin_65k: int
    tokens_per_update: int
    decay_steps_65k: int
    decay_steps_262k: int


@dataclass(frozen=True)
class Control:
    added_updates: float
    estimated: bool
    change_65k: dict[str, Estimate]
    final_262k_minus_65k: dict[str, Estimate]


@dataclass(frozen=True)
class Cost:
    mode: str
    flops_per_update_65k: int
    flops_per_update_262k: int
    equivalent_65k_updates: float
    max_65k_updates: int


@dataclass(frozen=True)
class Unavailable:
    recipient: str
    target: int
    cost: Cost
    status: str = "unavailable"
    equal_budget: None = None


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    budget: Budget
    added_tokens: int
    parent: dict[str, Estimate]
    final_262k: dict[str, Estimate]
    change_262k: dict[str, Estimate]
    observed: dict[int, Control]
    bracket: tuple[int, int]
    upper_weight: float | None
    equal_budget: Control
    extra_512: Control | None
    cost: Cost | None = None


def _schedule(size: str, phase: LCEPhase) -> LadderSchedule:
    mesh = Layout(4, 4) if size == "d1536" and phase == LCE_65K else None
    return ladder_schedule(_extension_layout(size, phase, mesh).rung)


def _flops_per_update(size: str, phase: LCEPhase) -> int:
    schedule = _schedule(size, phase)
    # Inherited QK scales leave Grug's attention shapes and analytic work unchanged.
    model = lce_model(schedule.model, phase)
    per_example, _ = _compute_flops(model_config=model)
    rows, remainder = divmod(schedule.tokens_per_step, model.max_seq_len)
    if remainder:
        raise ValueError("Expected a complete batch of training sequences")
    return int(per_example * rows)


def _budget(size: str) -> Budget:
    short = _schedule(size, LCE_65K)
    long = _schedule(size, LCE_262K)
    short_tokens = short.tokens_per_step // LCE_65K.seq_len * LCE_65K.seq_len
    long_tokens = long.tokens_per_step // LCE_262K.seq_len * LCE_262K.seq_len
    if short.steps != long.steps or short_tokens != long_tokens:
        raise ValueError(f"Different clocks or training tokens per update for {size}")
    return Budget(
        DIRECT_65K[size][1] - short.steps,
        short_tokens,
        lce_continuation(short.steps, LCE_65K).schedule_extension.steps,
        lce_continuation(long.steps, LCE_262K).schedule_extension.steps,
    )


def _read(
    root: Path, panel: Panel, size: str, target: int, origin: int, extras: tuple[int, ...]
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    parent, start = DIRECT_65K[size]
    segment = PILOT.fullmatch(parent.removeprefix("grug/"))
    assert segment is not None
    files = [(_path(root, size, target), f"grug/{PILOTS[size]}", target), (_path(root, size, 0), parent, 0)]
    for offset in extras:
        # At d1024, u768 belongs to the parent and u896/1024 to its continuation.
        update = origin + offset
        run = parent if update <= int(segment[4]) else f"grug/{EXTENSIONS[size]}"
        path = root / f"cg169-b262-{size}-65dir-u{update}-a.jsonl"
        files.append((path, run, offset))

    lengths = None
    for path, run, offset in files:
        expected = f"{PUBLISHED_PREFIX}/{run}/{D2048_65K_VERSION}/checkpoints/step-{start + offset}"
        with path.open() as stream:
            rows = list(map(json.loads, stream))
        first = rows[0]
        # _samples also rejects mixed checkpoint, attention and corpus identities within each file.
        identity = first["size"], first["checkpoint"], first["dataset_hash"], attention_settings(first)
        if identity != (size, expected, panel.sha256, INHERITED):
            raise ValueError(f"Unexpected checkpoint, corpus or inference settings in {path}")
        counts = {r["uid"]: r["n_tokens"] for r in rows if r["source"] == "book" and r["condition"] == "full"}
        if lengths is not None and counts != lengths:
            raise ValueError(f"Changed book target token counts in {path}")
        lengths = counts

    samples = _samples([path for path, _, _ in files], panel.corpus, "book", False)
    final, *controls = np.stack([samples[k] for k in METRICS], axis=-1).swapaxes(0, 1)
    return final, dict(zip((0, *extras), controls, strict=True))


def compare(
    root: Path,
    panel: Panel,
    recipient: str,
    target: int,
    *,
    match_flops: bool = False,
    equivalent_65k_updates: float | None = None,
) -> Result | Unavailable:
    """Compare the requested 262K pilot with 65K controls at equal tokens, FLOPs or supplied time."""
    if match_flops and equivalent_65k_updates is not None:
        raise ValueError("Choose one cost match")
    if target not in COST_TARGETS[recipient]:
        raise ValueError(f"Expected a registered target from {COST_TARGETS[recipient]} for {recipient}")
    budget = _budget(recipient)
    cost = None
    at: float = target
    saves = DIRECT_SAVES[recipient]
    if match_flops or equivalent_65k_updates is not None:
        saves = COST_SAVES[recipient]
        short = _flops_per_update(recipient, LCE_65K)
        long = _flops_per_update(recipient, LCE_262K)
        at = target * long / short if equivalent_65k_updates is None else equivalent_65k_updates
        cost = Cost("analytic_flops" if match_flops else "supplied_time", short, long, at, saves[-1] - budget.origin_65k)
        if match_flops and at > cost.max_65k_updates:
            return Unavailable(recipient, target, cost)
        if not math.isfinite(at) or not 0 < at <= cost.max_65k_updates:
            raise ValueError(f"Expected positive extra 65K updates through {cost.max_65k_updates}, got {at}")
    offsets = tuple(t - budget.origin_65k for t in saves)
    lower = max(t for t in (0, *offsets) if t <= at)
    upper = min(t for t in offsets if t >= at)
    if cost is None:
        extras = tuple(t for t in offsets if t <= upper or recipient == "d2048")
    else:
        extras = tuple(t for t in offsets if lower <= t <= upper)
    final, controls = _read(root, panel, recipient, target, budget.origin_65k, extras)
    parent = controls[0]
    observed = {t: Control(t, False, _summary(y - parent), _summary(final - y)) for t, y in controls.items() if t}
    weight = None
    if lower == upper:
        equal = observed[lower]
    else:
        weight = (at - lower) / (upper - lower)
        estimate = controls[lower] + weight * (controls[upper] - controls[lower])
        equal = Control(at, True, _summary(estimate - parent), _summary(final - estimate))

    return Result(
        recipient,
        target,
        budget,
        target * budget.tokens_per_update,
        _summary(parent),
        _summary(final),
        _summary(final - parent),
        {t: c for t, c in observed.items() if t <= upper},
        (lower, upper),
        weight,
        equal,
        observed[512] if recipient == "d2048" and cost is None else None,
        cost,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--recipient", choices=TARGETS, required=True)
    parser.add_argument("--target", type=int, required=True)
    clock = parser.add_mutually_exclusive_group()
    clock.add_argument("--match-flops", action="store_true")
    clock.add_argument("--equivalent-65k-updates", type=float, metavar="U")
    args = parser.parse_args()
    result = compare(
        args.root,
        Panel(args.corpus, ORIGINAL_PANEL),
        args.recipient,
        args.target,
        match_flops=args.match_flops,
        equivalent_65k_updates=args.equivalent_65k_updates,
    )
    record = asdict(result)
    if result.cost is None:
        del record["cost"]
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
