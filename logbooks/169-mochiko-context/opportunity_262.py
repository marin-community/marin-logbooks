# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare switching to 262K with spending the same additional tokens at 65K.

    uv run python -m logbooks.169-mochiko-context.opportunity_262 \
        --root scratch/scores --corpus /tmp/m169-longbooks262-v1.jsonl.gz \
        --recipient d1536 --target 754

Score one specified 262K endpoint on the original 24 books. Every score,
including continued 65K training, uses 262K inference with inherited
attention. Observed keys and brackets are extra 65K updates from the
direct parent. For a lower bound of zero use change_262k. Equal-budget
values use linear interpolation in updates unless measured exactly.
The d2048 +512 comparison is a separate sensitivity.

Changes subtract the initial parent. Contrasts subtract continued 65K
from the 262K endpoint. Negative contrasts favor 262K for BPB and positive
ones favor 262K for gain. Paired 95% intervals resample books, excluding
interpolation and training uncertainty. Matching nominal input tokens
leaves differences in attention cost, the reshuffled data stream and
the length of the linear learning-rate decay.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_65K, LCE_262K, lce_continuation
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import ladder_schedule
from experiments.grug.moe_hero_ep.mochiko import Layout

from .analysis import Estimate, attention_settings
from .direct_262 import METRICS, PILOTS, _path, _summary
from .direct_transfer import Panel
from .long_books import ORIGINAL_PANEL
from .long_transfer import EXTENSIONS
from .matched_exposure import INHERITED, _samples
from .train import D2048_65K_VERSION, DIRECT_65K, PUBLISHED_PREFIX, _extension_layout

TARGETS = {"d768": (95,), "d1024": (254,), "d1536": (128, 754), "d2048": (128,)}
DIRECT_SAVES = {"d768": (384,), "d1024": (768,), "d1536": (1792, 2048, 2304, 2560), "d2048": (4352, 4608)}


@dataclass(frozen=True)
class Budget:
    origin_65k: int
    tokens_per_update: int
    decay_steps_65k: int
    decay_steps_262k: int


@dataclass(frozen=True)
class Control:
    added_updates: int
    estimated: bool
    change_65k: dict[str, Estimate]
    final_262k_minus_65k: dict[str, Estimate]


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


def _budget(size: str) -> Budget:
    mesh = Layout(4, 4) if size == "d1536" else None
    short = ladder_schedule(_extension_layout(size, LCE_65K, mesh).rung)
    long = ladder_schedule(_extension_layout(size, LCE_262K, None).rung)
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
    # The d2048 parent is the terminal save of a different pilot segment.
    continuation = f"grug/{EXTENSIONS[size]}" if size == "d2048" else parent
    files = [(_path(root, size, target), f"grug/{PILOTS[size]}", target), (_path(root, size, 0), parent, 0)]
    for offset in extras:
        path = root / f"cg169-b262-{size}-65dir-u{origin + offset}-a.jsonl"
        files.append((path, continuation, offset))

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


def compare(root: Path, panel: Panel, recipient: str, target: int) -> Result:
    """Compare the requested 262K pilot with observed and matched-token 65K controls."""
    if target not in TARGETS[recipient]:
        raise ValueError(f"Expected a registered target from {TARGETS[recipient]} for {recipient}")
    budget = _budget(recipient)
    offsets = tuple(t - budget.origin_65k for t in DIRECT_SAVES[recipient])
    lower = max(t for t in (0, *offsets) if t <= target)
    upper = min(t for t in offsets if t >= target)
    extras = tuple(t for t in offsets if t <= upper or recipient == "d2048")
    final, controls = _read(root, panel, recipient, target, budget.origin_65k, extras)
    parent = controls[0]
    observed = {t: Control(t, False, _summary(y - parent), _summary(final - y)) for t, y in controls.items() if t}
    weight = None
    if lower == upper:
        equal = observed[target]
    else:
        weight = (target - lower) / (upper - lower)
        estimate = controls[lower] + weight * (controls[upper] - controls[lower])
        equal = Control(target, True, _summary(estimate - parent), _summary(final - estimate))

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
        observed[512] if recipient == "d2048" else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--recipient", choices=TARGETS, required=True)
    parser.add_argument("--target", type=int, required=True)
    args = parser.parse_args()
    result = compare(args.root, Panel(args.corpus, ORIGINAL_PANEL), args.recipient, args.target)
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
