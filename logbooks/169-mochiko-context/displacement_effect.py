# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test whether relocating earlier mentions or passages improves use of genuine distant history.

    uv run python -m logbooks.169-mochiko-context.displacement_effect --recipient d768 --panel cross

Use --treatment tile for the terminal 128K passage experiment at d1536
or d2048 and --treatment replayspan for the 128-token verbatim test.
Use --panel fresh for replication. Each width needs only its own three
raw and three mean score files per source. The primary mean spans updates
8, 16, 32 and 64. Compare far against near and unchanged on the same
shuffle. Require at least .0005 lower full BPB, higher G64 and at most
.0005 higher 4K, 16K and 64K BPB for both controls in both sources.

Add --swapped for the far and near means. Require at least .0005 higher
benefit (swapped minus full) and no higher swapped BPB. Here short is 64K
and gain is G64. The 4096-byte sensitivity drops trios and pairs exceeding
the bridge limit in either direction. Exclusion removes a single project
from ordinary comparisons and its entire donor block from exchange tests.

BPB pools bytes within each source and averages sources equally. Percentile
intervals and pass fractions resample paired documents for the ordinary
gate and whole donor blocks for exchanges, conditional on the trained runs.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .contrast_effect import Joint
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _joint, _passes
from .direct_transfer import Panel
from .displacement import MOVE_PILOTS
from .exchange_gap import BRIDGE_LIMIT, Block, _check_models, _draws, _metrics
from .exchange_gap import _read as _read_exchange
from .horizon_262 import _summary
from .matched_continuation import DIRECT_65K
from .paired_control import Trajectory
from .periodic_effect import DOMAINS, METHODS, SOURCES, TARGET, Levels, _read
from .pool_audit import overlapping_uid
from .pool_effect import Metrics
from .prefix_swap import _bridges, paired_blocks, verified_scores
from .repeat_262 import GROUPS, PANELS
from .repeat_pilots import ORIGINAL_SEED, repeat_pilot
from .train import MOVE_SEEDS, PILOT_WINDOW, REPLAY_PILOTS, REPLAY_SEEDS, TILE_PILOTS

COMPARISONS = (("far", "near"), ("far", "original"), ("near", "original"))


class Treatment(StrEnum):
    MENTION = "move"
    PASSAGE = "tile"
    REPLAY = "replayspan"


@dataclass(frozen=True)
class Outcome:
    levels: dict[str, Metrics]
    changes: dict[str, Metrics]
    joint: dict[str, Joint]


@dataclass(frozen=True)
class Exchange:
    documents: int
    pairs: int
    trios: int
    max_bridge_bytes: int
    far: Metrics
    near: Metrics
    far_minus_near: Metrics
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
    treatment: Treatment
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


def _ordinary(levels: Levels) -> tuple[dict[str, Outcome], dict[str, Joint]]:
    changes = {f"{a}_minus_{b}": levels[a] - levels[b] for a, b in COMPARISONS}
    masks = {key: np.stack([_passes(x) for x in delta]) for key, delta in changes.items() if key.startswith("far_")}
    masks["all"] = np.logical_and.reduce(list(masks.values()))
    domains = {
        source: Outcome(
            {name: _summary(x[i]) for name, x in levels.items()},
            {name: _summary(x[i]) for name, x in changes.items()},
            {name: _joint(x[i]) for name, x in masks.items()},
        )
        for i, source in enumerate(SOURCES)
    }
    return domains, {name: _joint(x[: len(DOMAINS)].all(axis=0)) for name, x in masks.items()}


def _blocks(
    root: Path,
    tag: str,
    panel: Panel,
    size: str,
    checkpoints: dict[str, str],
    hashes: dict[str, str],
    exclude_overlap: str | None,
    treatment: Treatment,
) -> list[Block]:
    directory = panel.corpus.parent
    digest, examples = _read_exchange(directory / f"m169-{tag}-m64-marin.jsonl.gz")
    plan = directory / f"m169-{tag}-pairs64.json"
    source = PANELS[tag][0]
    if examples[0].source != source:
        raise ValueError(f"Unexpected exchange domain for {tag}")
    scores = []
    for arm in ("far", "near"):
        suffix = f"{tag}-{size}-262x16{treatment}{arm}mean-u{TARGET}-a.jsonl"
        data = verified_scores(examples, digest, root / f"cg169-{suffix}", root / f"cg169-m64{suffix}", "64k")
        if data.original_hash != panel.sha256 or data.model.checkpoint != checkpoints[f"mean_{arm}"]:
            raise ValueError("Exchange requires the same original panel and four-save mean")
        scores.append(data)
    _check_models(scores[0], scores[1], "64k", native_pair=True)
    groups = paired_blocks(examples, "64k", plan, scores)
    hashes[tag + "_exchange"] = digest
    hashes[tag + "_plan"] = json.loads(plan.read_text())["sha256"]
    uid = None
    if tag == "project262" and exclude_overlap is not None:
        uid = overlapping_uid(panel.sha256, (ex.uid for ex in examples), exclude_overlap)
    units = []
    for group in groups:
        bridge = _bridges(group, "64k")
        if any(ex.uid == uid for ex in group):
            continue
        bits = np.array(
            [[sum(s.bits[source, ex.uid, cap] for ex in group) for cap in ("64k", "full", "swapped")] for s in scores]
        )
        units.append(Block(len(group), sum(len(ex.target.encode()) for ex in group), (bridge, bridge), bits))
    return units


def _exchange(data: dict[str, list[Block]], limit: int | None) -> Sensitivity:
    groups = {
        source: [b for b in units if limit is None or (b.documents == 2 and max(b.max_bridge_bytes) <= limit)]
        for source, units in data.items()
    }
    draws = {source: _draws(source, g) for source, g in groups.items() if g}
    unavailable = {s: "No eligible exchange blocks" for s in data if s not in draws}
    if unavailable:
        unavailable["book_code"] = "Need eligible blocks in both sources"
    else:
        draws["book_code"] = (draws["book"] + draws["code"]) / 2
        groups["book_code"] = groups["book"] + groups["code"]
    masks, outcomes = {}, {}
    for source, samples in draws.items():
        units = groups[source]
        delta = samples[:, 0] - samples[:, 1]
        swap = delta[:, 2]
        masks[source] = (swap - delta[:, 1] >= TOLERANCE) & (swap <= 0)
        pairs = sum(b.documents == 2 for b in units)
        outcomes[source] = Exchange(
            sum(b.documents for b in units),
            pairs,
            len(units) - pairs,
            max(max(b.max_bridge_bytes) for b in units),
            _metrics(samples[:, 0]),
            _metrics(samples[:, 1]),
            _metrics(delta),
            _joint(masks[source]),
        )
    joint = None if unavailable else _joint(masks["book"] & masks["code"])
    return Sensitivity(limit, outcomes, unavailable, joint)


def compare(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    *,
    treatment: Treatment = Treatment.MENTION,
    exclude_overlap: str | None = None,
    swapped: bool = False,
) -> Result:
    """Read a single width, keeping ordinary and block-bootstrap decisions separate."""
    if recipient not in DIRECT_65K or not any(panels.keys() == set(GROUPS[g]) for g in PANELS_USED):
        raise ValueError("Select a registered width and one complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Exclusion requires project262")
    if treatment == Treatment.PASSAGE:
        pilots, seed = TILE_PILOTS, ORIGINAL_SEED
    elif treatment == Treatment.REPLAY:
        pilots, seed = REPLAY_PILOTS, REPLAY_SEEDS[recipient]
    else:
        pilots, seed = MOVE_PILOTS, MOVE_SEEDS[recipient]
    if (recipient, "far") not in pilots:
        raise ValueError(f"No {treatment} pilot at {recipient}")
    suffix = "" if seed == ORIGINAL_SEED else f"s{seed}"
    steps = tuple(DIRECT_65K[recipient][1] + t for t in PILOT_WINDOW)
    runs = [Trajectory("original", f"262x16dir{suffix}", repeat_pilot(recipient, seed, "full"), steps)]
    for arm in ("far", "near"):
        runs.append(Trajectory(arm, f"262x16{treatment}{arm}", pilots[recipient, arm], steps))
    reference, checkpoints = {}, {}
    levels = {run.arm: _read(root, panels, recipient, run, reference, checkpoints, exclude_overlap) for run in runs}
    outcomes: dict[str, dict[str, Outcome]] = {source: {} for source in SOURCES}
    both = {}
    for method in METHODS:
        domains, both[method] = _ordinary({arm: x[method] for arm, x in levels.items()})
        for source in SOURCES:
            outcomes[source][method] = domains[source]
    documents = {
        PANELS[tag][0]: sum(row.condition == "full" for row in rows.values()) for tag, rows in reference.items()
    }
    documents["code"] -= int(exclude_overlap is not None)
    hashes = {tag: panel.sha256 for tag, panel in panels.items()}
    exchange = {}
    if swapped:
        data = {
            PANELS[tag][0]: _blocks(root, tag, panel, recipient, checkpoints, hashes, exclude_overlap, treatment)
            for tag, panel in panels.items()
        }
        exchange = {"all": _exchange(data, None), "pairs4096": _exchange(data, BRIDGE_LIMIT)}
    return Result(
        recipient,
        treatment,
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
    )


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--recipient", choices=DIRECT_65K, required=True)
    parser.add_argument("--treatment", type=Treatment, choices=list(Treatment), default=Treatment.MENTION)
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--swapped", action="store_true")
    args = parser.parse_args(argv)
    result = compare(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        treatment=args.treatment,
        exclude_overlap=args.exclude_overlap,
        swapped=args.swapped,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
