# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare a history contrast or transfer with its parent and constituent means.

    uv run python -m logbooks.169-mochiko-context.contrast_effect \
        --panel cross --recipient d768 --target 64 --strength 1.5 --matched
    uv run python -m logbooks.169-mochiko-context.contrast_effect \
        --panel cross --recipient d768 --target 64 --strength 1 --matched --anchor cut

The contrast is cut + strength * (full - cut). --matched adds the 65K
mean matched to one 262K trajectory in analytic FLOPs. --anchor cut or
matched evaluates matched + strength * (full - anchor). Each constituent
mean requires its own scored manifest. The cut transfer uses three training
trajectories, the others two. Deltas subtract each reference from the model.
A joint pass requires lower full BPB, higher G64 and at
most .0005 higher BPB at 4K, 64K and (where measured) 16K. The bootstrap
resamples paired documents within each source. book_code weights sources equally.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import history_contrast, history_transfer
from .analysis import Key, Score, _check_corpus, _check_match, _estimate, attention_settings, read_scores
from .budget_decision import TOLERANCE
from .chunk_boundary import CUT_PILOTS
from .conditional_ensemble import _samples
from .corpus import TOKENIZER_REVISION
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .matched_continuation import MATCHED_PILOTS, offsets
from .matched_exposure import INHERITED
from .mean_262 import WINDOWS
from .mean_transfer import _mean_id
from .paired_control import Summary
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .train import DIRECT_65K

ANCHORS = ("cut", "matched")


@dataclass(frozen=True)
class Joint:
    passed: bool
    pass_fraction: float


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    strength: float
    mean_window: tuple[int, ...]
    matched_mean_window: tuple[int, ...]
    checkpoints: dict[str, str]
    panels: dict[str, str]
    documents: dict[str, int]
    levels: Summary
    outcomes: Summary
    joint: dict[str, dict[str, Joint]]


def _candidate(anchor: str | None) -> str:
    return "contrast" if anchor is None else f"transfer_{anchor}"


def _read(
    root: Path,
    tag: str,
    panel: Panel,
    size: str,
    target: int,
    strength: float,
    matched: tuple[int, ...],
    anchor: str | None,
) -> tuple[dict[str, str], dict[str, dict[Key, Score]]]:
    source = PANELS[tag][0]
    caps = DEFAULT_CAPS if tag == "b262" else HISTORY_GRID
    parent, start = DIRECT_65K[size]
    prefix = f"cg169-{tag}-{size}-"
    paths = {"parent": root / f"{prefix}65dir-a.jsonl"}
    checkpoints = {"parent": _checkpoint(parent, start)}
    steps = WINDOWS[size, target]
    means = [("mean_full", "262x16dir", PILOTS[size], steps)]
    if anchor != "matched":
        means.append(("mean_cut", "262x16chunk", CUT_PILOTS[size], steps))
    if matched:
        means.append(("mean_matched", "65matched", MATCHED_PILOTS[size], matched))
    for arm, label, pilot, window in means:
        paths[arm] = root / f"{prefix}{label}mean-u{target}-a.jsonl"
        checkpoints[arm] = _mean_id(paths[arm], [_checkpoint(f"grug/{pilot}", start + t) for t in window])

    candidate = _candidate(anchor)
    if anchor is None:
        trial = f"contrast-u{target}"
        donors = ("full", "cut")
        validate = history_contrast.checkpoint_id
    else:
        trial = f"transfer-u{target}-{anchor}"
        donors = ("full", "matched", "cut") if anchor == "cut" else ("full", "matched")
        validate = history_transfer.checkpoint_id
    paths[candidate] = root / f"{prefix}262x16{trial}-g{round(100 * strength)}-a.jsonl"
    with paths[candidate].open() as rows:
        first = json.loads(next(rows))
    if first["strength"] != strength or first.get("anchor") != anchor:
        raise ValueError(f"Unexpected strength or anchor in {paths[candidate]}")
    for arm in donors:
        mean = TemporalMean(tuple(Endpoint(**s) for s in first[f"{arm}_sources"]))
        if mean.metadata()["checkpoint"] != checkpoints[f"mean_{arm}"]:
            raise ValueError(f"{candidate} does not use the scored {arm} mean")
    checkpoints[candidate] = first["checkpoint"]

    scores = {}
    for arm, path in paths.items():
        with path.open() as rows:
            for row in map(json.loads, rows):
                model = validate(row) if arm == candidate else row["checkpoint"]
                identity = row["source"], row["size"], model, row["dataset_hash"], attention_settings(row)
                if (
                    identity != (source, size, checkpoints[arm], panel.sha256, INHERITED)
                    or row.get("global_kv") is not None
                ):
                    raise ValueError(f"Unexpected model, corpus or attention in {path}")
                if row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION:
                    raise ValueError(f"Unexpected tokenizer in {path}")
        data = read_scores(path)
        if arm == "parent":
            _check_corpus(panel.corpus, data, caps, [source], 0)
        else:
            _check_match(scores["parent"], data)
            if any(r.n_tokens != scores["parent"][key].n_tokens for key, r in data.items()):
                raise ValueError(f"Changed target token counts in {path}")
        scores[arm] = data
    return checkpoints, scores


def compare(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    target: int,
    strength: float,
    *,
    matched: bool = False,
    anchor: str | None = None,
) -> Result:
    """Estimate paired effects and the fraction of draws jointly passing all guards."""
    if recipient not in CUT_PILOTS or (target != 64 and (target != 128 or recipient not in ("d1536", "d2048"))):
        raise ValueError("Use 64 updates at any registered width or 128 at d1536 or d2048")
    if anchor is not None and (anchor not in ANCHORS or not matched):
        raise ValueError("History transfer requires --matched and --anchor cut or matched")
    strengths = history_contrast.STRENGTHS if anchor is None else history_transfer.STRENGTHS
    if strength not in strengths or not any(panels.keys() == set(group) for group in GROUPS.values()):
        raise ValueError("Select a registered strength and one complete panel")
    window: tuple[int, ...] = ()
    if matched:
        window = offsets(recipient)[:4] if target == 64 else offsets(recipient)[1:]
    checkpoints, documents, scores = {}, {}, {}
    for tag, panel in panels.items():
        identity, data = _read(root, tag, panel, recipient, target, strength, window, anchor)
        if checkpoints and checkpoints != identity:
            raise ValueError("Different checkpoints or mean metadata across sources")
        checkpoints = identity
        documents[PANELS[tag][0]] = sum(r.condition == "full" for r in data["parent"].values())
        for arm, rows in data.items():
            scores.setdefault(arm, {}).update(rows)

    caps = DEFAULT_CAPS if "b262" in panels else HISTORY_GRID
    draws = _samples(scores["parent"], list(documents), list(caps[:-1]), list(scores.values()))
    candidate = _candidate(anchor)
    index = list(scores).index(candidate)
    levels, outcomes, joint = {}, {}, {}
    for source, values in draws.items():
        values["G4"] = values["4k"] - values["full"]
        values["G64"] = values["64k"] - values["full"]
        levels[source], outcomes[source], joint[source] = {}, {}, {}
        for col, arm in enumerate(scores):
            levels[source][arm] = {metric: _estimate(x[:, col]) for metric, x in values.items()}
            if arm in (candidate, "mean_cut"):
                continue
            name = f"{candidate}_minus_{arm}"
            delta = {metric: x[:, index] - x[:, col] for metric, x in values.items()}
            outcomes[source][name] = {metric: _estimate(x) for metric, x in delta.items()}
            passed = (delta["full"] < 0) & (delta["G64"] > 0)
            for cap in ("4k", "16k", "64k"):
                if cap in delta:
                    passed &= delta[cap] <= TOLERANCE
            joint[source][name] = Joint(bool(passed[0]), float(np.mean(passed[1:])))
    hashes = {tag: panel.sha256 for tag, panel in panels.items()}
    return Result(
        recipient,
        target,
        strength,
        WINDOWS[recipient, target],
        window,
        checkpoints,
        hashes,
        documents,
        levels,
        outcomes,
        joint,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=GROUPS, required=True)
    parser.add_argument("--recipient", choices=CUT_PILOTS, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument(
        "--strength",
        type=float,
        required=True,
        help=f"Contrast {history_contrast.STRENGTHS} or transfer {history_transfer.STRENGTHS}",
    )
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--anchor", choices=ANCHORS, help="Score a transfer instead of a contrast. Requires --matched.")
    args = parser.parse_args()
    if args.anchor and not args.matched:
        parser.error("--anchor requires --matched")
    strengths = history_contrast.STRENGTHS if args.anchor is None else history_transfer.STRENGTHS
    if args.strength not in strengths:
        parser.error(f"Use --strength in {strengths} for this model")
    panels = {}
    for tag in GROUPS[args.panel]:
        name = "longbooks262" if tag == "b262" else tag
        panels[tag] = Panel(args.corpus_dir / f"m169-{name}-v1.jsonl.gz", PANELS[tag][1])
    result = compare(
        args.root, panels, args.recipient, args.target, args.strength, matched=args.matched, anchor=args.anchor
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
