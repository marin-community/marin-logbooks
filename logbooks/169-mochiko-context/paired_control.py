# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare direct 262K training with measured 65K saves at matched analytic FLOPs.

    uv run python -m logbooks.169-mochiko-context.paired_control \
        --root scratch/scores --panel cross --recipient d768 --target 64 --mean

Use 64 at every width or 128 at d1536 and d2048. --mean adds two four-save
weight means. Every save is rounded independently to the nearest 65K update.
The filename uses the 262K target for both arms. All models use inherited
262K inference. Matched over full FLOPs compares extra training after the
shared parent. Intervals resample paired documents within each source.
Negative BPB and positive gain differences favor the first named arm.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_65K, LCE_262K

from .analysis import Estimate, _check_corpus, _check_match, _estimate, attention_settings, read_scores
from .conditional_ensemble import _samples
from .corpus import TOKENIZER_REVISION
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .matched_continuation import MATCHED_PILOTS, offsets
from .matched_exposure import INHERITED
from .mean_262 import WINDOWS
from .mean_transfer import _mean_id
from .opportunity_262 import _flops_per_update
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import SAVES, _source_paths
from .train import DIRECT_65K

type Summary = dict[str, dict[str, dict[str, Estimate]]]


@dataclass(frozen=True)
class Trajectory:
    """An endpoint pilot and the absolute steps owned by its training trajectory."""

    arm: str
    stem: str
    pilot: str
    steps: tuple[int, ...]
    mean_suffix: str = "mean"


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    matched_updates: int
    full_flops: int
    matched_flops: int
    matched_over_full_flops: float
    mean_window: tuple[int, ...]
    matched_mean_window: tuple[int, ...]
    checkpoints: dict[str, str]
    panels: dict[str, str]
    documents: dict[str, int]
    levels: Summary
    outcomes: Summary


def _read(
    root: Path,
    tag: str,
    panel: Panel,
    size: str,
    full: tuple[int, ...],
    matched: tuple[int, ...],
    *,
    include_parent: bool = True,
    additional: tuple[Trajectory, ...] = (),
) -> tuple[dict[str, str], int, dict[str, np.ndarray]]:
    """Pair endpoint scores and optional four-save means from the shared parent."""
    source = PANELS[tag][0]
    caps = DEFAULT_CAPS if tag == "b262" else HISTORY_GRID
    parent, start = DIRECT_65K[size]
    prefix = f"cg169-{tag}-{size}-"
    files = {}
    if include_parent:
        files["parent"] = (root / f"{prefix}65dir-a.jsonl", _checkpoint(parent, start))
    suffix = f"-u{full[-1]}-a.jsonl"
    manifests = {}
    for run in (
        Trajectory("full", "262x16dir", PILOTS[size], tuple(start + t for t in full)),
        Trajectory("matched", "65matched", MATCHED_PILOTS[size], tuple(start + t for t in matched)),
        *additional,
    ):
        last = _checkpoint(f"grug/{run.pilot}", run.steps[-1])
        files[f"raw_{run.arm}"] = (root / f"{prefix}{run.stem}{suffix}", last)
        if len(run.steps) == SAVES:
            path = root / f"{prefix}{run.stem}{run.mean_suffix}{suffix}"
            paths = _source_paths(last, list(run.steps))
            files[f"mean_{run.arm}"] = (path, _mean_id(path, list(paths)))
            # The aligned split and matched means share three physical donors.
            # _mean_id checks each file internally, then we bind the shared manifests.
            with path.open() as rows:
                for donor in json.loads(next(rows))["temporal_sources"]:
                    if manifests.setdefault(donor["path"], donor) != donor:
                        raise ValueError(f"Different manifests for shared donor {donor['path']}")

    scores = []
    for path, checkpoint in files.values():
        with path.open() as rows:
            for row in map(json.loads, rows):
                identity = row["source"], row["size"], row["checkpoint"], row["dataset_hash"], attention_settings(row)
                if identity != (source, size, checkpoint, panel.sha256, INHERITED) or row.get("global_kv") is not None:
                    raise ValueError(f"Unexpected model, corpus or attention in {path}")
                if row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION:
                    raise ValueError(f"Unexpected tokenizer in {path}")
        data = read_scores(path)
        if scores:
            _check_match(scores[0], data)
            if any(r.n_tokens != scores[0][k].n_tokens for k, r in data.items()):
                raise ValueError(f"Changed target token counts in {path}")
        else:
            _check_corpus(panel.corpus, data, caps, [source], 0)
        scores.append(data)

    # The source-specific draws reuse the same ordered documents at every cap.
    views = _samples(scores[0], [source], list(caps[:-1]), scores)[source]
    views["G4"] = views["4k"] - views["full"]
    views["G64"] = views["64k"] - views["full"]
    matrix = np.stack([views[m] for m in (*caps, "G4", "G64")], axis=-1).swapaxes(0, 1)
    checkpoints = {key: checkpoint for key, (_, checkpoint) in files.items()}
    count = sum(r.condition == "full" for r in scores[0].values())
    return checkpoints, count, dict(zip(files, matrix, strict=True))


def compare(root: Path, panels: dict[str, Panel], recipient: str, target: int, *, mean: bool = False) -> Result:
    """Compare equal-cost endpoints and optionally their means, always relative to the same parent."""
    if recipient not in MATCHED_PILOTS or (target != 64 and (target != 128 or recipient not in ("d1536", "d2048"))):
        raise ValueError("Use 64 at any registered width or 128 at d1536 or d2048")
    if not any(panels.keys() == set(group) for group in GROUPS.values()):
        raise ValueError("Select one complete panel")
    full = WINDOWS[recipient, target]
    matched = offsets(recipient)[:4] if target == 64 else offsets(recipient)[1:]
    short, long = (_flops_per_update(recipient, phase) for phase in (LCE_65K, LCE_262K))
    for t, u in zip(full, matched, strict=True):
        if 2 * abs(u * short - t * long) > short:
            raise ValueError(f"65K update {u} is not the nearest FLOP match for 262K update {t}")
    if not mean:
        full, matched = full[-1:], matched[-1:]

    checkpoints, documents, draws = {}, {}, {}
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        identity, documents[source], draws[source] = _read(root, tag, panel, recipient, full, matched)
        if checkpoints and identity != checkpoints:
            raise ValueError("Different checkpoints or mean metadata across sources")
        checkpoints = identity
    if "code" in draws:
        draws["book_code"] = {k: (v + draws["code"][k]) / 2 for k, v in draws["book"].items()}
    caps = DEFAULT_CAPS if "b262" in panels else HISTORY_GRID

    def summarize(values: np.ndarray) -> dict[str, Estimate]:
        return {m: _estimate(x) for m, x in zip((*caps, "G4", "G64"), values.T, strict=True)}

    levels, outcomes = {}, {}
    for source, arms in draws.items():
        levels[source] = {key: summarize(values) for key, values in arms.items()}
        outcomes[source] = effects = {}
        for method in ("raw", "mean") if mean else ("raw",):
            a, b = arms[f"{method}_full"], arms[f"{method}_matched"]
            effects[f"{method}_full_minus_matched"] = summarize(a - b)
            effects[f"{method}_full_minus_parent"] = summarize(a - arms["parent"])
            effects[f"{method}_matched_minus_parent"] = summarize(b - arms["parent"])
    return Result(
        recipient,
        target,
        matched[-1],
        target * long,
        matched[-1] * short,
        matched[-1] * short / (target * long),
        full if mean else (),
        matched if mean else (),
        checkpoints,
        {tag: panel.sha256 for tag, panel in panels.items()},
        documents,
        levels,
        outcomes,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=GROUPS, required=True)
    parser.add_argument("--recipient", choices=MATCHED_PILOTS, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--mean", action="store_true")
    args = parser.parse_args()
    panels = {}
    for tag in GROUPS[args.panel]:
        name = "longbooks262" if tag == "b262" else tag
        panels[tag] = Panel(args.corpus_dir / f"m169-{name}-v1.jsonl.gz", PANELS[tag][1])
    result = compare(args.root, panels, args.recipient, args.target, mean=args.mean)
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
