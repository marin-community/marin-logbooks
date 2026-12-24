# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare the native four-save means on the 108 balanced 262K MRCR conversations.

Score the seed-matched reference, near and far with temporal_mean --token-losses
and all five prompt conditions. Report loss on the whole teacher-forced answer
body and its first 16 tokens after the supplied nonce. Removal deletes all
turns with the requested prompt, so it also shortens the conversation.
Distances count Marin tokens following the requested answer through the nonce.
Intervals resample conversations within the nine original generator cells.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, Key, Score, _check_corpus, _check_match, _estimate, attention_settings, read_scores
from .direct_transfer import Panel
from .history_ensemble import _losses
from .history_view import HISTORY_PILOTS, HISTORY_SEEDS
from .matched_exposure import INHERITED
from .mean_transfer import _mean_id
from .mrcr import CONDITIONS, NEEDLES, RESAMPLES
from .mrcr_replication import CONTEXT_262K, DISTANCE_BINS
from .repeat_262 import _checkpoint
from .repeat_pilots import repeat_pilot
from .train import DIRECT_65K, PILOT_WINDOW

PANEL_SHA256 = "508bd0d040f72daa19e1898460f2f3acce8e0ed670862e45c09024cf3890484c"
BANDS = DISTANCE_BINS[CONTEXT_262K]
PER_CELL = 12
OPENING = 16
ARMS = ("reference", "near", "far")


@dataclass(frozen=True)
class Group:
    conversations: int
    target_bytes: int
    target_tokens: int
    first16_tokens: int
    estimates: dict[str, dict[str, Estimate]]


@dataclass(frozen=True)
class Report:
    recipient: str
    seed: int
    dataset_hash: str
    checkpoints: dict[str, str]
    groups: dict[str, Group]


def _read(path: Path, size: str, pilot: str) -> tuple[str, dict[Key, Score], dict[Key, float]]:
    saves = [_checkpoint(f"grug/{pilot}", DIRECT_65K[size][1] + t) for t in PILOT_WINDOW]
    identity = _mean_id(path, saves)
    scores = read_scores(path)
    with path.open() as stream:
        first = json.loads(next(stream))
    if first["size"] != size or attention_settings(first) != INHERITED:
        raise ValueError(f"Expected native inherited 262K scoring in {path}")
    if "token_bits" not in first:
        raise ValueError(f"Rescore all five conditions with --token-losses for {path}")
    tokens = _losses(path, scores)
    if any(np.any(x < 0) for x in tokens.values()):
        raise ValueError(f"Negative token loss in {path}")
    return identity, scores, {k: float(x[:OPENING].sum()) for k, x in tokens.items()}


def _group(rows: list[Score], weights: np.ndarray, bits: np.ndarray, opening: np.ndarray) -> Group:
    sizes = weights @ np.array([[r.n_bytes, r.n_tokens, min(r.n_tokens, OPENING)] for r in rows])
    byte, token, first = np.split(sizes, 3, axis=1)
    recent, full, removed = (weights @ arm for arm in bits)
    start_recent, start_full, start_removed = (weights @ arm for arm in opening)
    values = {
        "bpb_4k": recent / byte,
        "bpb_full": full / byte,
        "g4": (recent - full) / byte,
        "bpb_removed": removed / byte,
        "benefit_bpb": (removed - full) / byte,
        "ppl_4k": np.exp2(recent / token),
        "ppl_full": np.exp2(full / token),
        "first16_4k_bpt": start_recent / first,
        "first16_full_bpt": start_full / first,
        "first16_removed_bpt": start_removed / first,
        "first16_benefit_bpt": (start_removed - start_full) / first,
    }
    estimates = {}
    for i, arm in enumerate(ARMS):
        estimates[arm] = {name: _estimate(v[:, i]) for name, v in values.items()}
        for j in range(i):
            estimates[f"{arm}_minus_{ARMS[j]}"] = {name: _estimate(v[:, i] - v[:, j]) for name, v in values.items()}
    return Group(len(rows), int(byte[0, 0]), int(token[0, 0]), int(first[0, 0]), estimates)


def compare(panel: Panel, recipient: str, *, reference: Path, near: Path, far: Path) -> Report:
    """Validate all score inputs and share stratified draws across models and conditions."""
    seed = HISTORY_SEEDS[recipient]
    pilots = [repeat_pilot(recipient, seed, "full"), *(HISTORY_PILOTS[recipient, a] for a in ARMS[1:])]
    files = [_read(path, recipient, pilot) for path, pilot in zip((reference, near, far), pilots, strict=True)]
    base = files[0][1]
    _check_corpus(panel.corpus, base, None, None, 0)
    rows = [row for _, row in sorted(base.items()) if row.condition == "full"]
    if rows[0].dataset_hash != panel.sha256 or base.keys() != {("mrcr", r.uid, c) for r in rows for c in CONDITIONS}:
        raise ValueError("Expected the registered 262K MRCR panel with all five conditions")
    for _, other, _ in files[1:]:
        _check_match(base, other)
        if any(other[key].n_tokens != score.n_tokens for key, score in base.items()):
            raise ValueError("Answer tokenization changed between models")
    if any(r.distance is None or r.distance < BANDS[0] for r in rows):
        raise ValueError("Missing or invalid MRCR distance")
    needles = np.array([r.needles for r in rows])
    lower = np.array(BANDS)[np.searchsorted(BANDS, [r.distance for r in rows], side="right") - 1]
    cells = {(count, start): PER_CELL for count in NEEDLES for start in BANDS}
    if Counter(zip(needles, lower, strict=True)) != cells:
        raise ValueError("Expected twelve conversations per needle count and distance band")

    # The 262K generator uses inclusive lower bounds, including exact 64K/128K ties.
    rng = np.random.default_rng(0)
    weights = np.ones((RESAMPLES + 1, len(rows)))
    for count, start in cells:
        weights[1:, (needles == count) & (lower == start)] = rng.multinomial(
            PER_CELL, np.full(PER_CELL, 1 / PER_CELL), size=RESAMPLES
        )
    keys = [[("mrcr", r.uid, c) for r in rows] for c in ("4k", "full", "remove_needle")]
    bits = np.array([[[s[k].bits for _, s, _ in files] for k in group] for group in keys])
    opening = np.array([[[o[k] for _, _, o in files] for k in group] for group in keys])
    selections = {"overall": np.ones(len(rows), dtype=bool), "distance>=65536": lower >= BANDS[1]}
    selections.update({f"needles={n}": needles == n for n in NEEDLES})
    for low, high in zip(BANDS, [*BANDS[1:], np.inf], strict=True):
        selections[f"distance=[{low},{high})"] = lower == low
    groups = {
        name: _group([rows[i] for i in np.flatnonzero(idx)], weights[:, idx], bits[:, idx], opening[:, idx])
        for name, idx in selections.items()
    }
    return Report(recipient, seed, panel.sha256, dict(zip(ARMS, [f[0] for f in files], strict=True)), groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipient", choices=tuple(HISTORY_SEEDS), required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    for arm in ARMS:
        parser.add_argument(f"--{arm}", type=Path, required=True)
    args = parser.parse_args()
    result = compare(
        Panel(args.corpus, PANEL_SHA256), args.recipient, reference=args.reference, near=args.near, far=args.far
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
