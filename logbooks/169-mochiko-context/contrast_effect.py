# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare a history contrast with its full-history mean, parent and optional 65K mean.

    uv run python -m logbooks.169-mochiko-context.contrast_effect \
        --panel cross --recipient d768 --target 64 --strength 1.5 --matched

Both full and cut mean scores pin the constituent manifests. --matched adds
the four-save 65K mean matched to one 262K trajectory in analytic FLOPs.
The contrast itself uses two trajectories. Deltas subtract each reference
from the contrast. A joint pass requires lower full BPB, higher G64 and at
most .0005 higher BPB at 4K, 64K and (where measured) 16K. The bootstrap
resamples paired documents within each source. book_code weights sources equally.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Key, Score, _check_corpus, _check_match, _estimate, attention_settings, read_scores
from .budget_decision import TOLERANCE
from .chunk_boundary import CUT_PILOTS
from .conditional_ensemble import _samples
from .corpus import TOKENIZER_REVISION
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .history_contrast import STRENGTHS, checkpoint_id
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


def _read(
    root: Path, tag: str, panel: Panel, size: str, target: int, strength: float, matched: tuple[int, ...]
) -> tuple[dict[str, str], dict[str, dict[Key, Score]]]:
    source = PANELS[tag][0]
    caps = DEFAULT_CAPS if tag == "b262" else HISTORY_GRID
    parent, start = DIRECT_65K[size]
    prefix = f"cg169-{tag}-{size}-"
    paths = {"parent": root / f"{prefix}65dir-a.jsonl"}
    checkpoints = {"parent": _checkpoint(parent, start)}
    steps = WINDOWS[size, target]
    means = [
        ("mean_full", "262x16dir", PILOTS[size], steps),
        ("mean_cut", "262x16chunk", CUT_PILOTS[size], steps),
    ]
    if matched:
        means.append(("mean_matched", "65matched", MATCHED_PILOTS[size], matched))
    for arm, label, pilot, window in means:
        paths[arm] = root / f"{prefix}{label}mean-u{target}-a.jsonl"
        checkpoints[arm] = _mean_id(paths[arm], [_checkpoint(f"grug/{pilot}", start + t) for t in window])

    paths["contrast"] = root / f"{prefix}262x16contrast-u{target}-g{round(100 * strength)}-a.jsonl"
    with paths["contrast"].open() as rows:
        first = json.loads(next(rows))
    if first["strength"] != strength:
        raise ValueError("Unexpected contrast strength")
    for arm in ("full", "cut"):
        mean = TemporalMean(tuple(Endpoint(**s) for s in first[f"{arm}_sources"]))
        if mean.metadata()["checkpoint"] != checkpoints[f"mean_{arm}"]:
            raise ValueError(f"Contrast does not use the scored {arm} mean")
    checkpoints["contrast"] = first["checkpoint"]

    scores = {}
    for arm, path in paths.items():
        with path.open() as rows:
            for row in map(json.loads, rows):
                model = checkpoint_id(row) if arm == "contrast" else row["checkpoint"]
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
    root: Path, panels: dict[str, Panel], recipient: str, target: int, strength: float, *, matched: bool = False
) -> Result:
    """Estimate paired contrast effects and the fraction of draws jointly passing all guards."""
    if recipient not in CUT_PILOTS or not (target == 64 or (recipient, target) == ("d1536", 128)):
        raise ValueError("Use 64 updates at d768, d1024 or d1536, or 128 at d1536")
    if strength not in STRENGTHS or not any(panels.keys() == set(group) for group in GROUPS.values()):
        raise ValueError("Select a registered strength and one complete panel")
    window: tuple[int, ...] = ()
    if matched:
        window = offsets(recipient)[:4] if target == 64 else offsets(recipient)[1:]
    checkpoints, documents, scores = {}, {}, {}
    for tag, panel in panels.items():
        identity, data = _read(root, tag, panel, recipient, target, strength, window)
        if checkpoints and checkpoints != identity:
            raise ValueError("Different checkpoints or mean metadata across sources")
        checkpoints = identity
        documents[PANELS[tag][0]] = sum(r.condition == "full" for r in data["parent"].values())
        for arm, rows in data.items():
            scores.setdefault(arm, {}).update(rows)

    caps = DEFAULT_CAPS if "b262" in panels else HISTORY_GRID
    draws = _samples(scores["parent"], list(documents), list(caps[:-1]), list(scores.values()))
    candidate = list(scores).index("contrast")
    levels, outcomes, joint = {}, {}, {}
    for source, values in draws.items():
        values["G4"] = values["4k"] - values["full"]
        values["G64"] = values["64k"] - values["full"]
        levels[source], outcomes[source], joint[source] = {}, {}, {}
        for col, arm in enumerate(scores):
            levels[source][arm] = {metric: _estimate(x[:, col]) for metric, x in values.items()}
            if arm in ("contrast", "mean_cut"):
                continue
            name = f"contrast_minus_{arm}"
            delta = {metric: x[:, candidate] - x[:, col] for metric, x in values.items()}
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
    parser.add_argument("--strength", type=float, choices=STRENGTHS, required=True)
    parser.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    panels = {}
    for tag in GROUPS[args.panel]:
        name = "longbooks262" if tag == "b262" else tag
        panels[tag] = Panel(args.corpus_dir / f"m169-{name}-v1.jsonl.gz", PANELS[tag][1])
    result = compare(args.root, panels, args.recipient, args.target, args.strength, matched=args.matched)
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
