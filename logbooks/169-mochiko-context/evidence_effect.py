# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare ways to learn from distant evidence at equal training tokens.

    uv run python -m logbooks.169-mochiko-context.evidence_effect --recipient d1024 --panel cross --swapped

Use --objective delta for differential vs late gradients, cue for aligned
vs shifted continuation keys, teacher for aligned vs random teacher orientation,
history for far vs near keys at one global layer, or weighting for current vs
delayed evidence. Each uses the same native shuffle for its width. Use
--exclude-overlap on cross for the project sensitivity. Re-run with
--panel fresh for replication. Raw u64 is a sensitivity for the primary
8/16/32/64 mean. On books and code separately require .0005 lower full
BPB, higher G64, and at most .0005 higher 4K, 16K and 64K BPB than both
placebo and native. The optional mean exchange additionally requires
.0005 more benefit (swapped minus full) and no higher swapped loss than
placebo. Cue and delta apply this exchange gate to the equal-source mean.
Other objectives require each source to pass it. Distraction is swapped minus
64K BPB. Report the complete point decision only when exchanges are supplied.

Paired document intervals and whole exchange-block intervals condition on
the trained runs. Their pass fractions use different resampling units.
Pooled estimates average the two domains after byte weighting within each.
The pairs4096 sensitivity keeps only pairs retaining at most 4096 extra
bytes beyond the recent 64K prompt in either direction.
Measure training costs separately for each objective.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from .chunk_effect import panel_paths
from .contrast_effect import Joint
from .cue_training import CUE_PILOTS
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _joint, _passes
from .direct_transfer import Panel
from .displacement_effect import Outcome, _exchange
from .exchange_gap import BRIDGE_LIMIT, Block, _paired
from .exchange_gap import _read as _read_exchange
from .history_view import HISTORY_PILOTS
from .horizon_262 import _summary
from .matched_continuation import DIRECT_65K
from .paired_control import Trajectory
from .periodic_effect import DOMAINS, METHODS, SOURCES, TARGET, Levels, _read
from .pool_audit import overlapping_uid
from .pool_effect import Metrics
from .prefix_swap import paired_blocks
from .repeat_262 import GROUPS, PANELS
from .repeat_pilots import ORIGINAL_SEED, repeat_pilot
from .temporal_mean import EVIDENCE_PILOTS, TEACHER_PILOTS
from .train import DELTA_PILOTS, EVIDENCE_SEEDS, PILOT_WINDOW


class Objective(StrEnum):
    WEIGHTING = "weighting"
    TEACHER = "teacher"
    HISTORY = "history"
    CUE = "cue"
    DELTA = "delta"


@dataclass(frozen=True)
class Arms:
    treatment: str
    placebo: str
    prefix: str
    pilots: dict[tuple[str, str], str]


TRIALS = {
    Objective.WEIGHTING: Arms("current", "delayed", "ev", EVIDENCE_PILOTS),
    Objective.TEACHER: Arms("aligned", "randomized", "tch", TEACHER_PILOTS),
    Objective.HISTORY: Arms("far", "near", "view", HISTORY_PILOTS),
    Objective.CUE: Arms("aligned", "shifted", "cue", CUE_PILOTS),
    Objective.DELTA: Arms("differential", "late", "delta", DELTA_PILOTS),
}


@dataclass(frozen=True)
class Exchange:
    documents: int
    pairs: int
    trios: int
    max_bridge_bytes: int
    treatment: Metrics
    placebo: Metrics
    treatment_minus_placebo: Metrics
    joint: Joint


@dataclass(frozen=True)
class Sensitivity:
    bridge_limit_bytes: int | None
    outcomes: dict[str, Exchange]
    unavailable: dict[str, str]
    both_sources: Joint | None


@dataclass(frozen=True)
class Result:
    recipient: str
    objective: Objective
    seed: int
    target: int
    mean_window: tuple[int, ...]
    checkpoints: dict[str, str]
    panels: dict[str, str]
    documents: dict[str, int]
    excluded: str | None
    outcomes: dict[str, dict[str, Outcome]]
    both_sources: dict[str, dict[str, Joint]]
    swapped: dict[str, Sensitivity]
    primary_passed: bool | None


def _ordinary(levels: Levels, arms: Arms) -> tuple[dict[str, Outcome], dict[str, Joint]]:
    t, p = arms.treatment, arms.placebo
    changes = {f"{a}_minus_{b}": levels[a] - levels[b] for a, b in ((t, p), (t, "native"), (p, "native"))}
    masks = {key: np.stack([_passes(x) for x in delta]) for key, delta in changes.items() if key.startswith(f"{t}_")}
    masks["all"] = np.logical_and.reduce(list(masks.values()))
    by_source = {
        source: Outcome(
            {name: _summary(x[i]) for name, x in levels.items()},
            {name: _summary(x[i]) for name, x in changes.items()},
            {name: _joint(x[i]) for name, x in masks.items()},
        )
        for i, source in enumerate(SOURCES)
    }
    return by_source, {key: _joint(x[: len(DOMAINS)].all(axis=0)) for key, x in masks.items()}


def _blocks(
    root: Path,
    tag: str,
    panel: Panel,
    recipient: str,
    checkpoints: dict[str, str],
    hashes: dict[str, str],
    exclude_overlap: str | None,
    arms: Arms,
) -> list[Block]:
    directory = panel.corpus.parent
    corpus = directory / f"m169-{tag}-m64-marin.jsonl.gz"
    plan = directory / f"m169-{tag}-pairs64.json"
    pair = arms.treatment, arms.placebo
    left, right = (f"{tag}-{recipient}-262x16{arms.prefix}{arm}mean-u{TARGET}-a.jsonl" for arm in pair)
    paths = (
        corpus,
        root / f"cg169-{left}",
        root / f"cg169-m64{left}",
        corpus,
        root / f"cg169-{right}",
        root / f"cg169-m64{right}",
    )
    source, models, blocks = _paired(paths, "64k", native_pair=True, pairing=plan)
    if source != PANELS[tag][0] or any(
        m.checkpoint != checkpoints[f"mean_{a}"] for a, m in zip(pair, models, strict=True)
    ):
        raise ValueError("Exchange requires the same source and registered means")
    # _paired validated the exchanged digest and both donor assignments.
    with paths[2].open() as scores:
        hashes[tag + "_exchange"] = json.loads(next(scores))["dataset_hash"]
    hashes[tag + "_plan"] = json.loads(plan.read_text())["sha256"]
    if tag == "project262" and exclude_overlap is not None:
        _, examples = _read_exchange(corpus)
        skip = overlapping_uid(panel.sha256, (ex.uid for ex in examples), exclude_overlap)
        groups = paired_blocks(examples, "64k", plan)
        blocks = [b for b, group in zip(blocks, groups, strict=True) if all(ex.uid != skip for ex in group)]
    return blocks


def _swapped(data: dict[str, list[Block]], limit: int | None) -> Sensitivity:
    # _exchange compares the first model to the second with exactly the
    # preregistered benefit and distraction guard used by displacement_effect.
    comparison = _exchange(data, limit)
    outcomes = {
        key: Exchange(x.documents, x.pairs, x.trios, x.max_bridge_bytes, x.far, x.near, x.far_minus_near, x.joint)
        for key, x in comparison.outcomes.items()
    }
    return Sensitivity(limit, outcomes, comparison.unavailable, comparison.both_sources)


def compare(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    *,
    exclude_overlap: str | None = None,
    swapped: bool = False,
    objective: Objective = Objective.WEIGHTING,
) -> Result:
    """Compare a width's two evidence arms to their own matched direct control."""
    if recipient not in EVIDENCE_SEEDS or not any(panels.keys() == set(GROUPS[g]) for g in PANELS_USED):
        raise ValueError("Select a registered width and a complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Exclusion requires project262")
    seed = EVIDENCE_SEEDS[recipient]
    arms = TRIALS[objective]
    if any((recipient, arm) not in arms.pilots for arm in (arms.treatment, arms.placebo)):
        raise ValueError(f"Missing registered {objective} pilots for {recipient}")
    suffix = "" if seed == ORIGINAL_SEED else f"s{seed}"
    steps = tuple(DIRECT_65K[recipient][1] + t for t in PILOT_WINDOW)
    runs = [Trajectory("native", f"262x16dir{suffix}", repeat_pilot(recipient, seed, "full"), steps)]
    runs.extend(
        Trajectory(a, f"262x16{arms.prefix}{a}", arms.pilots[recipient, a], steps)
        for a in (arms.treatment, arms.placebo)
    )
    reference, checkpoints = {}, {}
    levels = {run.arm: _read(root, panels, recipient, run, reference, checkpoints, exclude_overlap) for run in runs}
    outcomes: dict[str, dict[str, Outcome]] = {source: {} for source in SOURCES}
    both = {}
    for method in METHODS:
        domains, both[method] = _ordinary({arm: x[method] for arm, x in levels.items()}, arms)
        for source in SOURCES:
            outcomes[source][method] = domains[source]
    documents = {
        PANELS[tag][0]: sum(row.condition == "full" for row in rows.values()) for tag, rows in reference.items()
    }
    documents["code"] -= int(exclude_overlap is not None)
    hashes = {tag: panel.sha256 for tag, panel in panels.items()}
    exchange, passed = {}, None
    if swapped:
        data = {
            PANELS[tag][0]: _blocks(root, tag, panel, recipient, checkpoints, hashes, exclude_overlap, arms)
            for tag, panel in panels.items()
        }
        exchange = {"all": _swapped(data, None), "pairs4096": _swapped(data, BRIDGE_LIMIT)}
        check = exchange["all"].both_sources
        if check is not None:
            if objective in (Objective.CUE, Objective.DELTA):
                check = exchange["all"].outcomes["book_code"].joint
            passed = both["mean"]["all"].passed and check.passed
    return Result(
        recipient,
        objective,
        seed,
        TARGET,
        PILOT_WINDOW,
        checkpoints,
        hashes,
        documents,
        exclude_overlap,
        outcomes,
        both,
        exchange,
        passed,
    )


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--recipient", choices=EVIDENCE_SEEDS, required=True)
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--swapped", action="store_true")
    parser.add_argument("--objective", type=Objective, choices=list(Objective), default=Objective.WEIGHTING)
    args = parser.parse_args(argv)
    result = compare(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        exclude_overlap=args.exclude_overlap,
        swapped=args.swapped,
        objective=args.objective,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
