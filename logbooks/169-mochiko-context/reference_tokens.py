# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Partial-coverage LongPPL diagnostic for paired --token-losses files.

Adapt the selection thresholds from Qiao et al. (https://arxiv.org/pdf/2610.29352#page=4)
to an independent selector checkpoint and the scored recent suffix. Keep a selected
token only when one token in each comparison model covers exactly its UTF-8 span.
Different checkpoints can still share training data and tokenizer biases.

All BPB contributions divide by ALL target bytes. Gain is recent minus full.
Gaps are candidate minus reference. Per-token NLL uses only the indicated subset.
Pool within domains, then average domains equally. Counts always sum. Empty
subsets contribute zero BPB. Conditional estimates exclude draws missing the
denominator in any domain and return null if the observed subset is empty.
"""

import argparse
import gzip
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import NATURAL, RESAMPLES, SEED, Estimate, Key, _check_corpus, _check_match, _estimate, _select
from .attribution import token_ends, token_rows, tokenizer_for
from .corpus import Example

MAX_FULL_NATS = 2.0
MIN_GAIN_NATS = 2.0


@dataclass(frozen=True)
class Document:
    counts: dict[str, int]
    bits: np.ndarray  # [all/aligned/selected, reference/candidate, recent/full]


@dataclass(frozen=True)
class Diagnostic:
    source: str
    condition: str
    counts: dict[str, int]
    valid_draws: dict[str, int]
    estimates: dict[str, Estimate | None]


def _document(ex: Example, condition: str, tokenizers: tuple, rows: list[dict[Key, np.ndarray]]) -> Document:
    if not ex.prompts["full"].endswith(ex.prompts[condition]) or ex.prompts["full"] == ex.prompts[condition]:
        raise ValueError(f"Expected a shortened suffix for {ex.uid}")
    indices, losses = [], []
    for tok, scores in zip(tokenizers, rows, strict=True):
        ends = token_ends(tok, ex.target)
        pair = np.column_stack([scores[ex.source, ex.uid, name] for name in (condition, "full")])
        if len(pair) != len(ends):
            raise ValueError(f"Tokenization differs from scores for {ex.source}/{ex.uid}")
        indices.append({(a, b): i for i, (a, b) in enumerate(zip(np.r_[0, ends[:-1]], ends, strict=True))})
        losses.append(pair)

    recent, full = losses[0].T
    picked = (full * math.log(2) < MAX_FULL_NATS) & ((recent - full) * math.log(2) > MIN_GAIN_NATS)
    spans = sorted(indices[0].keys() & indices[1].keys() & indices[2].keys())
    select, left, right = [np.array([index[span] for span in spans], dtype=int) for index in indices]
    retained = picked[select]
    lengths = np.array([b - a for a, b in spans], dtype=int)
    aligned = np.stack((losses[1][left], losses[2][right]), axis=1)
    totals = np.stack([pair.sum(axis=0) for pair in losses[1:]])
    counts = dict(
        documents=1,
        target_bytes=len(ex.target.encode()),
        selector_tokens=len(picked),
        reference_tokens=len(losses[1]),
        candidate_tokens=len(losses[2]),
        aligned_tokens=len(spans),
        aligned_bytes=int(lengths.sum()),
        selector_picks=int(picked.sum()),
        selected_tokens=int(retained.sum()),
        selected_bytes=int(lengths[retained].sum()),
        selected_documents=int(retained.any()),
    )
    return Document(counts, np.stack((totals, aligned.sum(axis=0), aligned[retained].sum(axis=0))))


def _ratio(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.divide(x, y, out=np.full_like(x, np.nan), where=y > 0)


def _draws(source: str, docs: list[Document]) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    n = len(docs)
    rng = np.random.default_rng([SEED, NATURAL.index(source)])
    weights = np.ones((RESAMPLES + 1, n))
    weights[1:] = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES)
    counts = {k: weights @ np.array([doc.counts[k] for doc in docs]) for k in docs[0].counts}
    bits = np.einsum("qd,dsmt->qsmt", weights, np.stack([doc.bits for doc in docs]))
    size = counts["target_bytes"]
    metrics = dict(
        aligned_byte_share=counts["aligned_bytes"] / size,
        selected_byte_share=counts["selected_bytes"] / size,
        retained_pick_share=_ratio(counts["selected_tokens"], counts["selector_picks"]),
    )
    for i, subset in enumerate(("all", "aligned", "selected")):
        values = bits[:, i]
        gains = (values[:, :, 0] - values[:, :, 1]) / size[:, None]
        metrics[f"{subset}_reference_gain_bpb"] = gains[:, 0]
        metrics[f"{subset}_candidate_gain_bpb"] = gains[:, 1]
        metrics[f"{subset}_gain_gap_bpb"] = gains[:, 1] - gains[:, 0]
        if subset != "all":
            nll = _ratio(values * math.log(2), counts[f"{subset}_tokens"][:, None, None])
            for m, model in enumerate(("reference", "candidate")):
                metrics[f"{subset}_{model}_recent_nats"] = nll[:, m, 0]
                metrics[f"{subset}_{model}_full_nats"] = nll[:, m, 1]
                metrics[f"{subset}_{model}_gain_nats"] = nll[:, m, 0] - nll[:, m, 1]
            metrics[f"{subset}_full_gap_nats"] = nll[:, 1, 1] - nll[:, 0, 1]
            metrics[f"{subset}_gain_gap_nats"] = (
                metrics[f"{subset}_candidate_gain_nats"] - metrics[f"{subset}_reference_gain_nats"]
            )
    metrics["aligned_unselected_gap_bpb"] = metrics["aligned_gain_gap_bpb"] - metrics["selected_gain_gap_bpb"]
    metrics["unaligned_gap_bpb"] = metrics["all_gain_gap_bpb"] - metrics["aligned_gain_gap_bpb"]
    return {key: int(x[0]) for key, x in counts.items()}, metrics


def compare(
    corpus: Path,
    selector: Path,
    reference: Path,
    candidate: Path,
    tokenizers: tuple,
    *,
    sources: tuple[str, ...] = NATURAL,
    condition: str = "4k",
) -> list[Diagnostic]:
    """Select with one checkpoint and compare two others using paired document draws."""
    paths = selector, reference, candidate
    checkpoints = []
    for path in paths:
        with path.open() as stream:
            checkpoints.append(json.loads(next(stream))["checkpoint"])
    if checkpoints[0] in checkpoints[1:]:
        raise ValueError("Use a selector checkpoint distinct from both compared models")
    scores = [_select(path, [condition], sources) for path in paths]
    _check_corpus(corpus, scores[0], [condition], sources, 0)
    for other in scores[1:]:
        _check_match(scores[0], other)
    rows = [token_rows(path) for path in paths]
    with gzip.open(corpus, "rb") as stream:
        examples = [Example(**row) for row in map(json.loads, stream) if row["source"] in sources]
    counts, samples = {}, {}
    for source in sources:
        docs = sorted((ex for ex in examples if ex.source == source), key=lambda ex: ex.uid)
        counts[source], samples[source] = _draws(source, [_document(ex, condition, tokenizers, rows) for ex in docs])
    if len(samples) > 1:
        label = "natural" if set(samples) == set(NATURAL) else "equal_domain"
        counts[label] = {k: sum(d[k] for d in counts.values()) for k in counts[sources[0]]}
        # Requiring a finite mean keeps every domain's weight fixed for conditional losses.
        samples[label] = {k: np.mean([d[k] for d in samples.values()], axis=0) for k in samples[sources[0]]}
    result = []
    for source, metrics in samples.items():
        estimates = {}
        for key, x in metrics.items():
            finite = np.isfinite(x)
            estimates[key] = _estimate(x[finite]) if finite[0] and finite[1:].any() else None
        valid = {
            k: int(np.isfinite(metrics[k][1:]).sum())
            for k in ("all_gain_gap_bpb", "retained_pick_share", "aligned_full_gap_nats", "selected_full_gap_nats")
        }
        result.append(Diagnostic(source, condition, counts[source], valid, estimates))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--condition", default="4k")
    parser.add_argument("--sources", nargs="+", choices=NATURAL, default=NATURAL)
    args = parser.parse_args()
    paths = args.selector, args.reference, args.candidate
    tokenizers = tuple(map(tokenizer_for, paths))
    for row in compare(args.corpus, *paths, tokenizers, sources=tuple(args.sources), condition=args.condition):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
