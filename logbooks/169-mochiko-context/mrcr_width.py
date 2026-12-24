# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Forecast a terminal 262K four-save mean on 108 teacher-forced MRCR answers.

Use --corpus PANEL --anchor parent or progress. Staged switches just the
D2048 recipient to its staged means at 128 and 1833. Only --verify opens
the recipient terminal scores. D1024 and D1536 replay smaller donor ladders.

Primary adds the average smaller-width change to the recipient anchor.
Relative scales each change by recipient over donor anchor full BPB. Fit
log width to changes when at least two donors exist. Derive G4 as 4K minus
full and answer perplexity from full BPB and pooled bytes per Marin token.
Intervals use mrcr_effect's paired conversation draws conditional on these
runs. Errors are forecast minus observed. Negative absolute_minus_hold
favors the forecast for that metric.
"""

import argparse
import json
from bisect import bisect_right
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, Key, Score, _check_corpus, _check_match, _estimate
from .density_effect import _scores
from .direct_262 import BUDGETS
from .direct_transfer import Panel
from .fourth_width import RECIPIENT, WEIGHTS
from .history_mrcr import BANDS, PANEL_SHA256, PER_CELL
from .mean_transfer import _mean_id
from .mean_width import WIDTHS, Anchor, _runs
from .mrcr import CONDITIONS, NEEDLES
from .mrcr_effect import _groups

METRICS = ("4k", "full", "G4", "ppl_full")
DISTANT = f"distance=[{BANDS[-1]},inf)"
type Metrics = dict[str, Estimate]
type Scores = dict[Key, Score]


@dataclass(frozen=True)
class Outcome:
    levels: Metrics
    change: Metrics


@dataclass(frozen=True)
class Group:
    conversations: int
    target_bytes: int
    target_tokens: int
    donor_changes: dict[str, Metrics]
    forecast: dict[str, Outcome]
    actual: Outcome | None
    errors: dict[str, Metrics]
    absolute_minus_hold: dict[str, Metrics]


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    anchor: Anchor
    dataset_hash: str
    checkpoints: dict[str, dict[str, str]]
    log_width_weights: dict[str, float]
    groups: dict[str, Group]


def _validate(panel: Panel, scores: Scores) -> list[Score]:
    _check_corpus(panel.corpus, scores, None, None, 0)
    rows = [s for _, s in sorted(scores.items()) if s.condition == "full"]
    if scores.keys() != {("mrcr", r.uid, c) for r in rows for c in CONDITIONS}:
        raise ValueError("Expected all five MRCR conditions per conversation")
    cells = Counter((r.needles, bisect_right(BANDS, r.distance)) for r in rows if r.distance is not None)
    expected = {(n, i + 1): PER_CELL for n in NEEDLES for i in range(len(BANDS))}
    if len(rows) != sum(expected.values()) or cells != expected:
        raise ValueError("Expected twelve conversations per needle count and distance band")
    return rows


def _summary(values: np.ndarray) -> Metrics:
    return {name: _estimate(x) for name, x in zip(METRICS, values.T, strict=True)}


def _forecast(
    rows: list[Score],
    weights: np.ndarray,
    base: dict[str, Scores],
    final: dict[str, Scores],
    recipient: str,
    donors: tuple[str, ...],
    coefficients: dict[str, float],
) -> Group:
    sizes = weights @ np.array([[r.n_bytes, r.n_tokens] for r in rows])
    byte, token = sizes.T

    def bpb(scores: Scores) -> np.ndarray:
        # Reduce each file separately so adding verification cannot change the fit.
        bits = np.array([[scores["mrcr", r.uid, c].bits for c in ("4k", "full")] for r in rows])
        return (weights @ bits) / byte[:, None]

    def levels(loss: np.ndarray) -> np.ndarray:
        recent, full = loss.T
        return np.column_stack((recent, full, recent - full, np.exp2(full * byte / token)))

    anchor = bpb(base[recipient])
    start = np.stack([bpb(base[d]) for d in donors])
    end = np.stack([bpb(final[d]) for d in donors])
    delta = end - start
    if np.any(start[..., 1] <= 0) or np.any(anchor[:, 1] <= 0):
        raise ValueError("Relative transfer needs positive anchor full BPB")
    predicted = {
        "primary": anchor + delta.mean(axis=0),
        "relative": anchor + anchor[:, 1:] * (delta / start[..., 1:]).mean(axis=0),
        "nearest": anchor + delta[-1],
        "hold": anchor,
    }
    if coefficients:
        predicted["log_width"] = anchor + np.tensordot([coefficients[d] for d in donors], delta, axes=1)

    hold = levels(anchor)
    predictions = {name: levels(x) for name, x in predicted.items()}
    forecast = {name: Outcome(_summary(x), _summary(x - hold)) for name, x in predictions.items()}
    changes = {d: _summary(levels(end[i]) - levels(start[i])) for i, d in enumerate(donors)}
    actual, errors, comparisons = None, {}, {}
    if recipient in final:
        observed = levels(bpb(final[recipient]))
        actual = Outcome(_summary(observed), _summary(observed - hold))
        for name, x in predictions.items():
            errors[name] = _summary(x - observed)
            comparisons[name] = _summary(abs(x - observed) - abs(hold - observed))
    return Group(len(rows), int(byte[0]), int(token[0]), changes, forecast, actual, errors, comparisons)


def fit(
    root: Path,
    panel: Panel,
    recipient: str = RECIPIENT,
    *,
    anchor: Anchor = Anchor.PARENT,
    verify: bool = False,
) -> Result:
    """Project smaller-width changes using only the named recipient anchor until verification."""
    anchor = Anchor(anchor)
    if recipient not in WIDTHS[1:] or (anchor == Anchor.STAGED and recipient != RECIPIENT):
        raise ValueError("Choose a recipient with smaller donors. Staged requires d2048")
    donors = WIDTHS[: WIDTHS.index(recipient)]
    coefficients = {}
    if len(donors) >= 2:
        if recipient == RECIPIENT:
            weights = WEIGHTS
        else:
            a, b, c = np.log([int(d[1:]) for d in (*donors, recipient)])
            weights = np.array([(b - c) / (b - a), (c - a) / (b - a)])
        coefficients = dict(zip(donors, weights.tolist(), strict=True))

    base: dict[str, Scores] = {}
    final: dict[str, Scores] = {}
    checkpoints = {}
    for size in (*donors, recipient):
        checkpoints[size] = {}
        for key, (stem, paths) in _runs(size, anchor, terminal=size in donors or verify).items():
            path = root / f"cg169-repl262-{size}-{stem}-a.jsonl"
            identity = paths[0] if key == "parent" else _mean_id(path, paths)
            checkpoints[size][key] = identity
            scores = _scores(path, panel, "mrcr", size, identity)
            if base:
                reference = base[donors[0]]
                _check_match(reference, scores)
                if any(s.n_tokens != reference[k].n_tokens for k, s in scores.items()):
                    raise ValueError(f"Changed answer token counts in {path}")
            (final if key == "mean" else base)[size] = scores
    rows = _validate(panel, base[donors[0]])
    groups = {
        name: _forecast(subset, draws, base, final, recipient, donors, coefficients)
        for name, subset, draws in _groups(rows)
        if name in ("overall", DISTANT)
    }
    return Result(recipient, BUDGETS[recipient], anchor, panel.sha256, checkpoints, coefficients, groups)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--recipient", choices=WIDTHS[1:], default=RECIPIENT)
    parser.add_argument("--anchor", choices=list(Anchor), type=Anchor, default=Anchor.PARENT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = fit(args.root, Panel(args.corpus, PANEL_SHA256), args.recipient, anchor=args.anchor, verify=args.verify)
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
