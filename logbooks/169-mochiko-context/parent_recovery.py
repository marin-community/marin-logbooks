# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast the effect of 262K training from direct 65K parents and smaller donors.

    uv run python -m logbooks.169-mochiko-context.parent_recovery \
        --panel cross --recipient d1536 --target 64 --mean

Only --verify opens recipient post-training scores. --mean adds four-save
means to raw endpoints. Each prediction is training minus parent at fixed
inference settings. Donor mean is zero recovery. The primary forecast recovers
half the difference in parent harm relative to the mean donor. Harm is the
positive part of full minus 64K loss on each document, before pooling bytes.

Error is forecast minus observed. Positive advantage means less maximum
absolute error over full BPB and G64 than copying the mean donor change.
Intervals resample paired documents, conditional on the training runs.
Book and code receive equal weight in book_code.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import (
    RESAMPLES,
    SEED,
    SOURCES,
    Estimate,
    _check_corpus,
    _check_match,
    _estimate,
    _select,
    attention_settings,
)
from .boundary_transfer import DONORS
from .chunk_effect import panel_paths
from .corpus import TOKENIZER_REVISION
from .direct_262 import METRICS, PILOTS, _summary
from .direct_transfer import Panel
from .matched_exposure import INHERITED
from .mean_262 import WINDOWS
from .mean_transfer import _mean_id
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .train import DIRECT_65K

type Draws = dict[tuple[str, str], np.ndarray]
FOCUS = [METRICS.index(m) for m in ("full", "G64")]


@dataclass(frozen=True)
class Decomposition:
    parent_useful: Estimate
    parent_harm: Estimate
    useful_change: Estimate | None
    harm_reduction: Estimate | None
    gain_change: Estimate | None


@dataclass(frozen=True)
class Forecast:
    decomposition: dict[str, Decomposition]
    excess_parent_harm: Estimate
    prediction: dict[str, dict[str, Estimate]]
    actual: dict[str, Estimate] | None
    error: dict[str, dict[str, Estimate]]
    max_absolute_error: dict[str, Estimate]
    advantage_over_donor_mean: dict[str, Estimate]


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    donors: tuple[str, ...]
    mean_window: tuple[int, ...]
    checkpoints: dict[str, str]
    panels: dict[str, str]
    documents: dict[str, int]
    outcomes: dict[str, dict[str, Forecast]]


def _files(root: Path, tag: str, size: str, target: int, *, mean: bool, post: bool):
    parent, start = DIRECT_65K[size]
    prefix = f"cg169-{tag}-{size}-"
    yield "parent", root / f"{prefix}65dir-a.jsonl", _checkpoint(parent, start)
    if post:
        run = f"grug/{PILOTS[size]}"
        yield "raw", root / f"{prefix}262x16dir-u{target}-a.jsonl", _checkpoint(run, start + target)
        if mean:
            path = root / f"{prefix}262x16dirmean-u{target}-a.jsonl"
            yield "mean", path, _mean_id(path, [_checkpoint(run, start + t) for t in WINDOWS[size, target]])


def _read(
    root: Path, tag: str, panel: Panel, recipient: str, target: int, *, mean: bool, verify: bool
) -> tuple[dict[str, str], int, Draws]:
    source = PANELS[tag][0]
    identities, files = {}, {}
    reference = None
    for size in (*DONORS[recipient, target], recipient):
        for arm, path, checkpoint in _files(root, tag, size, target, mean=mean, post=size != recipient or verify):
            with path.open() as rows:
                for row in map(json.loads, rows):
                    identity = (
                        row["source"],
                        row["size"],
                        row["checkpoint"],
                        row["dataset_hash"],
                        attention_settings(row),
                    )
                    if (
                        identity != (source, size, checkpoint, panel.sha256, INHERITED)
                        or row.get("global_kv") is not None
                    ):
                        raise ValueError(f"Unexpected model, corpus or attention in {path}")
                    if row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION:
                        raise ValueError(f"Changed tokenization in {path}")
            scores = _select(path, ["4k", "64k"], [source])
            if reference is None:
                reference = scores
                _check_corpus(panel.corpus, reference, ["4k", "64k"], [source], 0)
            else:
                _check_match(reference, scores)
                if any(scores[key].n_tokens != ref.n_tokens for key, ref in reference.items()):
                    raise ValueError(f"Changed token counts in {path}")
            files[size, arm] = scores
            identities[f"{size}@{arm}"] = checkpoint

    # Use the same sorted UIDs and multinomial stream as analysis._draws. Split
    # the signed bit differences before averaging so opposing documents survive.
    assert reference is not None
    docs = sorted(uid for _, uid, cap in reference if cap == "full")
    n = len(docs)
    rng = np.random.default_rng([SEED, SOURCES.index(source)])
    counts = np.ones((RESAMPLES + 1, n))
    counts[1:] = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES)
    total_bytes = counts @ np.array([reference[source, uid, "full"].n_bytes for uid in docs])
    draws = {}
    for run, scores in files.items():
        short, mid, full = np.array([[scores[source, uid, cap].bits for uid in docs] for cap in ("4k", "64k", "full")])
        gain = mid - full
        bits = np.column_stack((short, mid, full, short - full, gain, gain.clip(min=0), (-gain).clip(min=0)))
        draws[run] = (counts @ bits) / total_bytes[:, None]
    return identities, n, draws


def _forecast(draws: Draws, donors: tuple[str, ...], recipient: str, method: str) -> Forecast:
    decomposition, changes = {}, {}
    for size in (*donors, recipient):
        before = draws[size, "parent"]
        end = draws.get((size, method))
        if end is None:
            decomposition[size] = Decomposition(_estimate(before[:, -2]), _estimate(before[:, -1]), None, None, None)
            continue
        delta = end - before
        changes[size] = delta[:, : len(METRICS)]
        decomposition[size] = Decomposition(
            _estimate(before[:, -2]),
            _estimate(before[:, -1]),
            _estimate(delta[:, -2]),
            _estimate(-delta[:, -1]),
            _estimate(delta[:, METRICS.index("G64")]),
        )
    donor_mean = np.mean([changes[d] for d in donors], axis=0)
    donor_harm = np.mean([draws[d, "parent"][:, -1] for d in donors], axis=0)
    excess = draws[recipient, "parent"][:, -1] - donor_harm
    # Recovery changes only full loss. A less harmed recipient has a negative excess.
    correction = excess[:, None] * np.array([0, 0, -1, 1, 1])
    predictions = {
        "zero": np.zeros_like(donor_mean),
        "donor_mean": donor_mean,
        "half_recovery": donor_mean + 0.5 * correction,
        "full_recovery": donor_mean + correction,
    }
    actual = changes.get(recipient)
    errors = {} if actual is None else {k: v - actual for k, v in predictions.items()}
    worst = {k: np.abs(v[:, FOCUS]).max(axis=1) for k, v in errors.items()}
    return Forecast(
        decomposition,
        _estimate(excess),
        {k: _summary(v) for k, v in predictions.items()},
        _summary(actual) if actual is not None else None,
        {k: _summary(v) for k, v in errors.items()},
        {k: _estimate(v) for k, v in worst.items()},
        {k: _estimate(worst["donor_mean"] - v) for k, v in worst.items()},
    )


def fit(
    root: Path, panels: dict[str, Panel], recipient: str, target: int, *, mean: bool = False, verify: bool = False
) -> Result:
    """Predict changes from the parent, optionally scoring the held recipient endpoint."""
    if (recipient, target) not in DONORS:
        raise ValueError("Use 64 for d1024, d1536 or d2048, or 128 for d2048")
    if not any(panels.keys() == set(group) for group in GROUPS.values()):
        raise ValueError("Select one complete panel")
    donors = DONORS[recipient, target]
    checkpoints, documents, draws = {}, {}, {}
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        ids, documents[source], draws[source] = _read(root, tag, panel, recipient, target, mean=mean, verify=verify)
        if checkpoints and ids != checkpoints:
            raise ValueError("Different checkpoints or mean metadata across sources")
        checkpoints = ids
    if "code" in draws:
        draws["book_code"] = {k: (v + draws["code"][k]) / 2 for k, v in draws["book"].items()}
    outcomes = {
        source: {m: _forecast(data, donors, recipient, m) for m in (("raw", "mean") if mean else ("raw",))}
        for source, data in draws.items()
    }
    hashes = {tag: p.sha256 for tag, p in panels.items()}
    window = WINDOWS[recipient, target] if mean else ()
    return Result(recipient, target, donors, window, checkpoints, hashes, documents, outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=GROUPS, required=True)
    parser.add_argument("--recipient", choices=("d1024", "d1536", "d2048"), required=True)
    parser.add_argument("--target", type=int, choices=(64, 128), required=True)
    parser.add_argument("--mean", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        args.target,
        mean=args.mean,
        verify=args.verify,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
