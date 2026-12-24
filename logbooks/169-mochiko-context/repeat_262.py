# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Replicate direct 262K training and weight averaging on paired native continuations.

    uv run python -m logbooks.169-mochiko-context.repeat_262 \
        --root scratch/scores --panel cross --recipient d768 --target 64 --mean

Select b262 for the original books, cross for 96 books and 63 projects, or
fresh for 96 more of each. Request --mean only at a registered window.
The default control matches analytic training FLOPs. Use --match tokens for
equal input tokens or --match none to open only parent and endpoint scores.
Controls interpolate between the enclosing 65K saves in added updates.
Beyond support only the within-trajectory changes are reported.

Every comparison subtracts its named reference at inherited 262K inference
settings. Negative BPB and positive gain changes favor the first model.
Intervals resample paired documents within source, conditional on training
and the linear control interpolation. Book and code have equal weight.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_65K, LCE_262K

from .analysis import Estimate, _estimate, attention_settings
from .corpus import TOKENIZER_REVISION
from .direct_262 import PILOTS, SAVES
from .direct_transfer import Panel
from .horizon import PILOT
from .long_books import DEFAULT_CAPS, HISTORY_GRID, ORIGINAL_PANEL
from .long_transfer import EXTENSIONS
from .matched_exposure import INHERITED, _samples
from .mean_262 import WINDOWS
from .mean_transfer import _mean_id
from .opportunity_262 import COST_SAVES, Cost, _budget, _flops_per_update
from .train import D2048_65K_VERSION, DIRECT_65K, PUBLISHED_PREFIX

GROUPS = {"b262": ("b262",), "cross": ("crossbooks262", "project262"), "fresh": ("newbooks262", "fresh262")}
# Decompressed corpus digests from the launch index.
PANELS = {
    "b262": ("book", ORIGINAL_PANEL),
    "crossbooks262": ("book", "3158ebe194af4ba16790dc09a3c496bd8083c817577f1e3131183657278eb6a3"),
    "project262": ("code", "43940ef867d12111cdefff8bac6781171254e9968eef6b5b298a6e5aed375b25"),
    "newbooks262": ("book", "09e9d7f3abe3c00a8896ef90c7bd07f3268e3e9b88e77ec2da82c7fe6d86926e"),
    "fresh262": ("code", "0fcffc4b54d056332abbf236fec425e372844ae25dfecacfdf3f3ba1572d9a46"),
}


@dataclass(frozen=True)
class Control:
    cost: Cost
    status: str
    # Absolute update numbers within the direct 65K phase, as in the score filenames.
    saves_65k: tuple[int, ...]
    upper_weight: float | None


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    mean_window: tuple[int, ...]
    mean_checkpoint: str | None
    origin_65k: int
    control: Control | None
    panels: dict[str, str]
    outcomes: dict[str, dict[str, dict[str, Estimate]]]


def _control(size: str, target: int, origin: int, match: str) -> Control | None:
    if match == "none":
        return None
    if match not in ("flops", "tokens"):
        raise ValueError("Match flops, tokens or none")
    short, long = (_flops_per_update(size, phase) for phase in (LCE_65K, LCE_262K))
    at = target * long / short if match == "flops" else float(target)
    saves = (origin, *COST_SAVES[size])
    cost = Cost("analytic_flops" if match == "flops" else "tokens", short, long, at, saves[-1] - origin)
    if at > cost.max_65k_updates:
        return Control(cost, "unavailable", (), None)
    lo = max(t for t in saves if t - origin <= at)
    hi = min(t for t in saves if t - origin >= at)
    if lo == hi:
        return Control(cost, "exact", (lo,), None)
    return Control(cost, "interpolated", (lo, hi), (at - (lo - origin)) / (hi - lo))


def _checkpoint(run: str, step: int) -> str:
    return f"{PUBLISHED_PREFIX}/{run}/{D2048_65K_VERSION}/checkpoints/step-{step}"


def _read(
    root: Path,
    tag: str,
    panel: Panel,
    size: str,
    target: int,
    window: tuple[int, ...],
    origin: int,
    control: Control | None,
) -> tuple[dict[str, dict[str, np.ndarray]], str | None]:
    source, _ = PANELS[tag]
    parent, start = DIRECT_65K[size]
    segment = PILOT.fullmatch(parent.removeprefix("grug/"))
    assert segment is not None
    pilot = f"grug/{PILOTS[size]}"
    prefix = f"cg169-{tag}-{size}-"
    files = {
        "parent": (root / f"{prefix}65dir-a.jsonl", _checkpoint(parent, start)),
        "raw": (root / f"{prefix}262x16dir-u{target}-a.jsonl", _checkpoint(pilot, start + target)),
    }
    mean_id = None
    if window:
        path = root / f"{prefix}262x16dirmean-u{target}-a.jsonl"
        mean_id = _mean_id(path, [_checkpoint(pilot, start + t) for t in window])
        files["mean"] = (path, mean_id)
    for t in control.saves_65k if control else ():
        if t != origin:
            run = parent if t <= int(segment[4]) else f"grug/{EXTENSIONS[size]}"
            files[str(t)] = (root / f"{prefix}65dir-u{t}-a.jsonl", _checkpoint(run, start + t - origin))

    caps = DEFAULT_CAPS if tag == "b262" else HISTORY_GRID
    counts = {}
    for path, checkpoint in files.values():
        with path.open() as stream:
            keys = set()
            for row in map(json.loads, stream):
                identity = row["source"], row["size"], row["checkpoint"], row["dataset_hash"], attention_settings(row)
                if identity != (source, size, checkpoint, panel.sha256, INHERITED):
                    raise ValueError(f"Unexpected model, corpus or attention in {path}")
                uid = row["uid"]
                keys.add((uid, row["condition"]))
                if (
                    row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION
                    or counts.setdefault(uid, row["n_tokens"]) != row["n_tokens"]
                ):
                    raise ValueError(f"Changed tokenization in {path}")
            if keys != {(uid, cap) for uid in counts for cap in caps}:
                raise ValueError(f"Missing or unexpected history scores in {path}")

    # _samples pairs by title/repository across every model and cap and checks corpus identities.
    samples = _samples([path for path, _ in files.values()], panel.corpus, source, "16k" in caps)
    values = dict(zip(files, np.stack(list(samples.values()), axis=-1).swapaxes(0, 1), strict=True))
    parent_scores, raw = values["parent"], values["raw"]
    effects = {"raw_minus_parent": raw - parent_scores}
    if window:
        effects["mean_minus_parent"] = values["mean"] - parent_scores
        effects["mean_minus_raw"] = values["mean"] - raw
    if control and control.saves_65k:
        values[str(origin)] = parent_scores
        matched = values[str(control.saves_65k[0])]
        if control.upper_weight is not None:
            matched = matched + control.upper_weight * (values[str(control.saves_65k[1])] - matched)
        effects["control_minus_parent"] = matched - parent_scores
        effects["raw_minus_control"] = raw - matched
        if window:
            effects["mean_minus_control"] = values["mean"] - matched
    return {k: dict(zip(samples, v.T, strict=True)) for k, v in effects.items()}, mean_id


def compare(
    root: Path, panels: dict[str, Panel], recipient: str, target: int, *, mean: bool = False, match: str = "flops"
) -> Result:
    """Read the requested endpoint and only the controls needed for its comparison."""
    if target not in SAVES[recipient] or (mean and (recipient, target) not in WINDOWS):
        raise ValueError("Use a registered direct endpoint and mean window")
    if not any(panels.keys() == set(group) for group in GROUPS.values()):
        raise ValueError("Use the original books or one paired book and code group")
    window = WINDOWS[recipient, target] if mean else ()
    origin = _budget(recipient).origin_65k
    control = _control(recipient, target, origin, match)
    curves, identities = {}, set()
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        curves[source], identity = _read(root, tag, panel, recipient, target, window, origin, control)
        identities.add(identity)
    if len(identities) != 1:
        raise ValueError("Changed temporal mean across panels")
    if "code" in curves:
        curves["book_code"] = {
            k: {m: (v + curves["code"][k][m]) / 2 for m, v in metrics.items()} for k, metrics in curves["book"].items()
        }
    outcomes = {
        source: {k: {m: _estimate(v) for m, v in metrics.items()} for k, metrics in effects.items()}
        for source, effects in curves.items()
    }
    hashes = {tag: panel.sha256 for tag, panel in panels.items()}
    return Result(recipient, target, window, identities.pop(), origin, control, hashes, outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=GROUPS, required=True)
    parser.add_argument("--recipient", choices=PILOTS, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--mean", action="store_true")
    parser.add_argument("--match", choices=("flops", "tokens", "none"), default="flops")
    args = parser.parse_args()
    panels = {}
    for tag in GROUPS[args.panel]:
        name = "longbooks262" if tag == "b262" else tag
        panels[tag] = Panel(args.corpus_dir / f"m169-{name}-v1.jsonl.gz", PANELS[tag][1])
    result = compare(args.root, panels, args.recipient, args.target, mean=args.mean, match=args.match)
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
