# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare full and 65,536-key reset training at the same 262K optimizer step.

    uv run python -m logbooks.169-mochiko-context.chunk_effect \
        --panel cross --recipient d768 --target 64 --mean

Choose b262 for the original 24 titles, cross for the 159-document replication
or fresh for the independent 192-document panel. All arms use unmodified
inference histories. --mean adds four-save means to the raw comparisons.
Differences are first minus second. Negative BPB and positive gain favor the
first arm. Intervals resample documents within each source, conditional on
these training runs. Book and code have equal weight in book_code.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate, attention_settings
from .chunk_boundary import CUT_PILOTS
from .corpus import TOKENIZER_REVISION
from .direct_262 import METRICS, PILOTS
from .direct_transfer import Panel
from .matched_exposure import INHERITED, _samples
from .mean_262 import WINDOWS
from .mean_transfer import _mean_id
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .train import DIRECT_65K


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    mean_window: tuple[int, ...]
    checkpoints: dict[str, str]
    panels: dict[str, str]
    documents: dict[str, int]
    outcomes: dict[str, dict[str, dict[str, Estimate]]]


def _read(
    root: Path, tag: str, panel: Panel, size: str, target: int, window: tuple[int, ...]
) -> tuple[dict[str, str], int, dict[str, np.ndarray]]:
    source = PANELS[tag][0]
    parent, start = DIRECT_65K[size]
    prefix = f"cg169-{tag}-{size}-"
    files = {"parent": (root / f"{prefix}65dir-a.jsonl", _checkpoint(parent, start))}
    for arm, label, pilot in (("full", "dir", PILOTS[size]), ("cut", "chunk", CUT_PILOTS[size])):
        run = f"grug/{pilot}"
        stem = f"{prefix}262x16{label}"
        files[f"raw_{arm}"] = (root / f"{stem}-u{target}-a.jsonl", _checkpoint(run, start + target))
        if window:
            path = root / f"{stem}mean-u{target}-a.jsonl"
            files[f"mean_{arm}"] = (path, _mean_id(path, [_checkpoint(run, start + t) for t in window]))

    counts = {}
    for path, checkpoint in files.values():
        with path.open() as rows:
            for row in map(json.loads, rows):
                identity = row["source"], row["size"], row["checkpoint"], row["dataset_hash"], attention_settings(row)
                if identity != (source, size, checkpoint, panel.sha256, INHERITED) or row.get("global_kv") is not None:
                    raise ValueError(f"Unexpected model, corpus or attention in {path}")
                if (
                    row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION
                    or counts.setdefault(row["uid"], row["n_tokens"]) != row["n_tokens"]
                ):
                    raise ValueError(f"Changed tokenization in {path}")

    # Validate every scored prompt and target used here against the corpus. Keep
    # both training arms and the 65K parent together for paired title/repo draws.
    samples = _samples([path for path, _ in files.values()], panel.corpus, source, False)
    draws = np.stack([samples[metric] for metric in METRICS], axis=-1).swapaxes(0, 1)
    levels = dict(zip(files, draws, strict=True))
    effects = {}
    for method in ("raw", "mean") if window else ("raw",):
        full, cut = levels[f"{method}_full"], levels[f"{method}_cut"]
        effects[f"{method}_full_minus_cut"] = full - cut
        effects[f"{method}_cut_minus_parent"] = cut - levels["parent"]
        effects[f"{method}_full_minus_parent"] = full - levels["parent"]
    return {key: checkpoint for key, (_, checkpoint) in files.items()}, len(counts), effects


def compare(root: Path, panels: dict[str, Panel], recipient: str, target: int, *, mean: bool = False) -> Result:
    """Estimate paired effects of access to history beyond fixed 65K boundaries."""
    if recipient not in CUT_PILOTS or (target != 64 and (target != 128 or recipient not in ("d1536", "d2048"))):
        raise ValueError("Use 64 updates at any registered width or 128 at d1536 or d2048")
    if not any(panels.keys() == set(group) for group in GROUPS.values()):
        raise ValueError("Select one complete panel")
    window = WINDOWS[recipient, target] if mean else ()
    checkpoints, documents, draws = {}, {}, {}
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        identity, documents[source], draws[source] = _read(root, tag, panel, recipient, target, window)
        if checkpoints and checkpoints != identity:
            raise ValueError("Different checkpoints or mean metadata across sources")
        checkpoints = identity
    if "code" in draws:
        draws["book_code"] = {key: (v + draws["code"][key]) / 2 for key, v in draws["book"].items()}
    outcomes = {
        source: {
            name: {m: _estimate(v) for m, v in zip(METRICS, values.T, strict=True)} for name, values in arms.items()
        }
        for source, arms in draws.items()
    }
    hashes = {tag: panel.sha256 for tag, panel in panels.items()}
    return Result(recipient, target, window, checkpoints, hashes, documents, outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=GROUPS, required=True)
    parser.add_argument("--recipient", choices=CUT_PILOTS, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--mean", action="store_true")
    args = parser.parse_args()
    panels = {}
    for tag in GROUPS[args.panel]:
        name = "longbooks262" if tag == "b262" else tag
        panels[tag] = Panel(args.corpus_dir / f"m169-{name}-v1.jsonl.gz", PANELS[tag][1])
    print(json.dumps(asdict(compare(args.root, panels, args.recipient, args.target, mean=args.mean)), allow_nan=False))


if __name__ == "__main__":
    main()
