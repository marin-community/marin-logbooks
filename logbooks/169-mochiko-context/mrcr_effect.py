# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired teacher-forced MRCR changes on the five-condition supplement.

Use --corpus PANEL --reference BASE CANDIDATE [CANDIDATE ...]. Each result
reports answer-body levels and candidate minus reference. Perplexity uses
each model's own tokens and is reported only as a level. Recovery divides
(remove_needle - full) by (query - oracle) in pooled loss and uses the same
oracle denominator gate as mrcr.summarize.

The 95% intervals share conversation draws across checkpoints and conditions.
Overall and needle groups use the exact mrcr.summarize weights. Each distance
band uses mrcr._draws within that band to keep its sample count fixed. Bands
are half-open in Marin tokens and follow the generator at 65K.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, Score, _check_corpus, _check_match, _estimate, read_scores
from .conditional_ensemble import _interval
from .mrcr import CONDITIONS, DISTANCE_BOUNDS, NEEDLES, _draws, _recovery
from .mrcr_replication import LOWER_BOUNDS

BANDS = sorted(set(LOWER_BOUNDS).union(DISTANCE_BOUNDS))


@dataclass(frozen=True)
class Result:
    group: str
    model: str
    reference: str | None
    conversations: int
    target_bytes: int
    target_tokens: int
    recent_bpb: Estimate
    full_bpb: Estimate
    gain_bpb: Estimate
    recovery: Estimate | None
    ppl_4k: Estimate
    ppl_full: Estimate
    delta_recent_bpb: Estimate | None
    delta_full_bpb: Estimate | None
    delta_gain_bpb: Estimate | None
    delta_recovery: Estimate | None


def _groups(rows: list[Score]):
    weights = _draws(rows)
    yield "overall", rows, weights
    for count in NEEDLES:
        indices = [i for i, row in enumerate(rows) if row.needles == count]
        if indices:
            yield f"needles={count}", [rows[i] for i in indices], weights[:, indices]
    if any(row.distance is None or row.distance < BANDS[0] for row in rows):
        raise ValueError("Expected MRCR targets outside the 4K suffix")
    for low, high in zip(BANDS, [*BANDS[1:], np.inf], strict=True):
        band = [r for r in rows if r.distance is not None and low <= r.distance < high]
        if band:
            yield f"distance=[{low},{high})", band, _draws(band)


def compare(corpus: Path, reference: Path, candidates: Sequence[Path]) -> list[Result]:
    """Pool bits and counts per bootstrap draw, pairing all models on identical answer bytes."""
    paths = [reference, *candidates]
    files = [read_scores(path) for path in paths]
    _check_corpus(corpus, files[0], None, None, 0)
    for other in files[1:]:
        _check_match(files[0], other)
    rows = [s for key, s in sorted(files[0].items()) if key[2] == "full"]
    if files[0].keys() != {("mrcr", row.uid, c) for row in rows for c in CONDITIONS}:
        raise ValueError("Expected all five MRCR conditions for every task")

    results = []
    for group, subset, weights in _groups(rows):
        uids = [row.uid for row in subset]
        sizes = weights @ np.array([row.n_bytes for row in subset])[:, None]
        bits = {c: np.array([[scores["mrcr", uid, c].bits for scores in files] for uid in uids]) for c in CONDITIONS}
        recent = (weights @ bits["4k"]) / sizes
        full = (weights @ bits["full"]) / sizes
        gain = (weights @ (bits["4k"] - bits["full"])) / sizes
        isolated = weights @ (bits["query"] - bits["oracle"])
        distracted = weights @ (bits["remove_needle"] - bits["full"])
        base_ratio = None
        for i, (path, scores) in enumerate(zip(paths, files, strict=True)):
            summary = _recovery(path, scores, uids, weights, None)
            # Token denominators and log bases cancel in the within-model ratio.
            ratio = distracted[:, i] / isolated[:, i] if summary.recovery is not None else None
            if i == 0:
                base_ratio = ratio
            results.append(
                Result(
                    group=group,
                    model=str(path),
                    reference=str(reference) if i else None,
                    conversations=len(uids),
                    target_bytes=int(sizes[0, 0]),
                    target_tokens=summary.tokens,
                    recent_bpb=_estimate(recent[:, i]),
                    full_bpb=_estimate(full[:, i]),
                    gain_bpb=_estimate(gain[:, i]),
                    recovery=summary.recovery,
                    ppl_4k=summary.ppl["4k"],
                    ppl_full=summary.ppl["full"],
                    delta_recent_bpb=_estimate(recent[:, i] - recent[:, 0]) if i else None,
                    delta_full_bpb=_estimate(full[:, i] - full[:, 0]) if i else None,
                    delta_gain_bpb=_estimate(gain[:, i] - gain[:, 0]) if i else None,
                    delta_recovery=(
                        _estimate(ratio - base_ratio) if i and ratio is not None and base_ratio is not None else None
                    ),
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("candidates", nargs="+", type=Path)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    if args.compact:
        print(
            "group n model | 4K BPB | full BPB | gain | recovery | PPL 4K | PPL full | Δ4K BPB | "
            "Δfull BPB | Δgain | Δrecovery (95% CI)"
        )
    for row in compare(args.corpus, args.reference, args.candidates):
        if args.compact:
            levels = row.recent_bpb, row.full_bpb, row.gain_bpb, row.recovery, row.ppl_4k, row.ppl_full
            changes = row.delta_recent_bpb, row.delta_full_bpb, row.delta_gain_bpb, row.delta_recovery
            label = f"{row.group} {row.conversations} {Path(row.model).name}"
            print(label, *map(_interval, (*levels, *changes)), sep=" | ")
        else:
            print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
