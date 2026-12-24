# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Choose one 1833-update D2048 cut schedule before opening its scores.

    uv run python -m logbooks.169-mochiko-context.terminal_cut --include-half --exclude-overlap

Each donor supplies the change in its final four-save mean relative to
ordinary training through the same update. D2048 supplies its u256 change.
Primary averages the four widths equally. For 65K chunks scale the observed
every-fourth effect by the ratio of cut counts. Optional period four uses
the measured 128K effects directly. Removed-pair ratios for ranking assume
intact documents and use the every-fourth 65K schedule as the unit.

Resample documents jointly across widths, arms and caps within each panel.
The joint pass probability is the product of the two panel pass fractions
under independence, conditional on the observed training runs. A draw passes
with at most .0005 BPB added loss or lost G64 in each source. Maximize removed
pairs subject to point penalties at most .0004 and joint probability at least
.70 on the complete panels. If none qualifies, maximize joint probability
for exploration. Break ties by lower worst penalty, then larger period.
The overlap sensitivity keeps that choice. Only --verify K reads a terminal
treatment. Errors subtract observations.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .budget_decision import TOLERANCE
from .chunk_boundary import HALF_CUT_PILOTS, HALF_HISTORY_WIDTH, TERMINAL_CUT_PILOTS, TERMINAL_CUT_SAVES, long_cut_saves
from .chunk_effect import panel_paths
from .density_effect import PANELS_USED, PROJECT_OVERLAP
from .direct_transfer import Panel
from .half_cut import Effect, _effect
from .long_interleave import PERIOD, _identity, _inputs
from .mean_ladder import _paths
from .repeat_262 import GROUPS, _checkpoint
from .risk_interleave import PanelMeans, _cuts
from .switch_transfer import Error, _errors
from .train import DIRECT_65K

SIZE = "d2048"
WINDOW = TERMINAL_CUT_SAVES[-4:]
TARGET = WINDOW[-1]
DONORS = {size: long_cut_saves(size)[-4:] for size in ("d768", "d1024", "d1536", SIZE)}
MAX_PENALTY = 0.0004
MIN_PROBABILITY = 0.70

type Draws = dict[str, np.ndarray]


@dataclass(frozen=True)
class Assessment:
    panels: dict[str, Effect]
    worst_penalty: float
    passed: bool
    joint_probability: float
    excluded_joint_probability: float | None


@dataclass(frozen=True)
class Candidate:
    pilot: str
    chunk_tokens: int
    cuts: int
    effect_scale: float
    removed_pair_ratio: float
    forecast: dict[str, Assessment]
    qualified: bool


@dataclass(frozen=True)
class Verification:
    period: int
    actual: Assessment
    errors: dict[str, dict[str, dict[str, Error]]]


@dataclass(frozen=True)
class Result:
    target: int
    mean_window: tuple[int, ...]
    donor_windows: dict[str, tuple[int, ...]]
    tolerance: float
    max_penalty: float
    min_probability: float
    panels: dict[str, str]
    documents: dict[str, int]
    exclude_overlap: str | None
    checkpoints: dict[str, str]
    candidates: dict[int, Candidate]
    selected: int
    exploratory: bool
    verification: Verification | None


def _paired(means: PanelMeans, arm: str) -> Draws:
    data = means.draws[arm]
    groups = {group: GROUPS[group] for group in PANELS_USED}
    if means.exclude_overlap is not None:
        groups["cross_excluded"] = ("crossbooks262", "excluded_project262")
    return {group: np.stack([data[book], data[code]]) for group, (book, code) in groups.items()}


def _standalone(size: str, run: str, window: tuple[int, ...]) -> list[str]:
    return [_checkpoint(f"grug/{run}", DIRECT_65K[size][1] + t) for t in window]


def _controls(means: PanelMeans, include_half: bool) -> tuple[Draws, dict[str, list[Draws]]]:
    # The D2048 u256 endpoint appears in two ordinary means. Require one
    # immutable donor manifest there in addition to PanelMeans' path checks.
    tag = next(iter(means.panels))
    manifests = {}
    name = f"262x16dirmean-u{TARGET}-a.jsonl"
    paths = _paths(SIZE, TARGET)
    means.read("direct", name, paths)
    _identity(means.root / f"cg169-{tag}-{SIZE}-{name}", paths, manifests)
    changes: dict[str, list[Draws]] = {"longmean": []}
    if include_half:
        changes["half"] = []

    for size, window in DONORS.items():
        donor = PanelMeans(means.root, means.panels, size, means.exclude_overlap)
        donor.reference.update(means.reference)
        # The old three-in-four treatment is an observed donor here.
        for key, filename, paths in _inputs(size, window, verify=True):
            if key not in ("fullmean", "longmean"):
                continue
            donor.read(key, filename, paths)
            if size == SIZE and key == "fullmean":
                _identity(means.root / f"cg169-{tag}-{size}-{filename}", paths, manifests)
        if include_half:
            paths = _standalone(size, HALF_CUT_PILOTS[size], window)
            donor.read("half", f"262x16halfcut4mean-u{window[-1]}-a.jsonl", paths)
        means.checkpoints.update({f"{size}_{arm}": identity for arm, identity in donor.checkpoints.items()})
        full = _paired(donor, "fullmean")
        for arm, effects in changes.items():
            effects.append({k: x - full[k] for k, x in _paired(donor, arm).items()})
    return _paired(means, "direct"), changes


def _forecast(full: Draws, changes: list[Draws], scale: float) -> dict[str, Draws]:
    levels = {method: {} for method in ("primary", "last", "smaller", "zero")}
    for group, base in full.items():
        effects = np.stack([donor[group] for donor in changes])
        levels["primary"][group] = base + scale * effects.mean(axis=0)
        levels["last"][group] = base + scale * effects[-1]
        levels["smaller"][group] = base + scale * effects[:-1].mean(axis=0)
        levels["zero"][group] = base
    return levels


def _assess(levels: Draws, full: Draws) -> Assessment:
    panels = {k: _effect(v, full[k]) for k, v in levels.items()}
    joint = {k: v.minus_full.noninferior["both_sources"] for k, v in panels.items()}
    fresh = joint["fresh"].pass_fraction
    return Assessment(
        panels,
        max(panels[k].worst_penalty["both_sources"].value for k in PANELS_USED),
        all(joint[k].passed for k in PANELS_USED),
        joint["cross"].pass_fraction * fresh,
        joint["cross_excluded"].pass_fraction * fresh if "cross_excluded" in joint else None,
    )


def _select(candidates: dict[int, Candidate]) -> int:
    def rank(period: int):
        candidate = candidates[period]
        primary = candidate.forecast["primary"]
        score = candidate.removed_pair_ratio if candidate.qualified else primary.joint_probability
        return candidate.qualified, score, -primary.worst_penalty, period

    return max(candidates, key=rank)


def fit(
    root: Path,
    panels: dict[str, Panel],
    *,
    include_half: bool = False,
    exclude_overlap: str | None = None,
    verify: int | None = None,
) -> Result:
    """Choose from unfiltered paired forecasts and optionally verify one named period."""
    if panels.keys() != {tag for group in PANELS_USED for tag in GROUPS[group]}:
        raise ValueError("Supply both complete cross and fresh panels")
    periods = [k for k in TERMINAL_CUT_PILOTS if k != PERIOD or include_half]
    if verify is not None and verify not in periods:
        raise ValueError("Verify a registered candidate. Period 4 requires --include-half")
    means = PanelMeans(root, panels, SIZE, exclude_overlap)
    full, changes = _controls(means, include_half)
    candidates = {}
    for period in periods:
        half = period == PERIOD
        cuts = _cuts(TARGET, period)
        scale = 1.0 if half else cuts / _cuts(TARGET, PERIOD)
        levels = _forecast(full, changes["half" if half else "longmean"], scale)
        forecast = {method: _assess(x, full) for method, x in levels.items()}
        primary = forecast["primary"]
        candidates[period] = Candidate(
            TERMINAL_CUT_PILOTS[period],
            HALF_HISTORY_WIDTH if half else 65_536,
            cuts,
            scale,
            2 / 3 if half else scale,
            forecast,
            primary.worst_penalty <= MAX_PENALTY and primary.joint_probability >= MIN_PROBABILITY,
        )

    selected = _select(candidates)
    verification = None
    if verify is not None:
        choice = candidates[verify]
        paths = _standalone(SIZE, choice.pilot, WINDOW)
        means.read(f"terminalcut{verify}", f"262x16terminalcut{verify}mean-u{TARGET}-a.jsonl", paths)
        actual = _paired(means, f"terminalcut{verify}")
        predictions = _forecast(full, changes["half" if verify == PERIOD else "longmean"], choice.effect_scale)
        errors = {
            k: _errors({method: prediction[k] for method, prediction in predictions.items()}, observed, "primary")
            for k, observed in actual.items()
        }
        verification = Verification(verify, _assess(actual, full), errors)
    return Result(
        TARGET,
        WINDOW,
        DONORS,
        TOLERANCE,
        MAX_PENALTY,
        MIN_PROBABILITY,
        {tag: panel.sha256 for tag, panel in panels.items()},
        means.documents,
        exclude_overlap,
        means.checkpoints,
        candidates,
        selected,
        not candidates[selected].qualified,
        verification,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--include-half", action="store_true")
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--verify", type=int, choices=TERMINAL_CUT_PILOTS)
    args = parser.parse_args()
    panels = {tag: panel for group in PANELS_USED for tag, panel in panel_paths(args.corpus_dir, group).items()}
    result = fit(
        args.root, panels, include_half=args.include_half, exclude_overlap=args.exclude_overlap, verify=args.verify
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
