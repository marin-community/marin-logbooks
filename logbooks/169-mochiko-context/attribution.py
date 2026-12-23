# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Attribute teacher-forced context gain to repeated byte strings on paired targets.

Each common segment starts and ends on token boundaries in both vocabularies.
Charge its bits to the last byte, then repeat with the first byte to quantify
boundary sensitivity. Only occurrences wholly in the visible prompt or earlier
target segments count. A recent match takes priority over a distant one.

--match suffix (default) tests the n-gram ending at the anchor byte. The first
n-1 bytes of a new copy may still count as other. --match span tests any n-gram
entirely inside the target covering that anchor. It uses future target bytes
only for post-hoc labels, leaving model inputs and losses unchanged. In both
modes, extended means a 2n-byte match in the same history. Early means a match
of n to 2n-1 bytes and can include any part of a short span in span mode.

All contributions use every target byte in the denominator. Add recent,
distant_only and other to obtain total. Add the two subcategories to recover
their parent. Gap signs are candidate minus reference. A segment's byte share
includes all bytes charged to that category, even when it straddles a boundary.

The categories describe where likelihood changes, without establishing copying,
causal dependence on a particular occurrence or free generation accuracy.
"""

import argparse
import gzip
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer
from transformers.convert_slow_tokenizer import bytes_to_unicode

from experiments.marin_tokenizer import marin_tokenizer

from .analysis import NATURAL, RESAMPLES, SEED, Estimate, Key, _check_corpus, _check_match, _estimate, _select
from .corpus import TOKENIZER_REVISION, Example, encode

BYTE_VALUES = {symbol: byte for byte, symbol in bytes_to_unicode().items()}
ANCHORS = ("last", "first")
NGRAMS = (16, 64)
MATCHES = ("suffix", "span")
LEAVES = ("other", "recent_early", "recent_extended", "distant_only_early", "distant_only_extended")
GROUPS = {
    "total": slice(None),
    "recent": slice(1, 3),
    "distant_only": slice(3, 5),
    **{name: slice(i, i + 1) for i, name in enumerate(LEAVES)},
}


def token_rows(path: Path) -> dict[Key, np.ndarray]:
    """Read unpadded target losses in bits by (source, uid, condition)."""
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["source"], row["uid"], row["condition"]
            if "token_bits" not in row:
                raise ValueError(f"Missing --token-losses for {key} in {path}")
            bits = np.asarray(row["token_bits"], dtype=np.float64)
            if key in rows or bits.shape != (row["n_tokens"],) or not bits.size:
                raise ValueError(f"Duplicate or wrong number of token losses for {key}")
            if not np.isfinite(bits).all() or np.any(bits < 0):
                raise ValueError(f"Invalid token losses for {key}")
            if bits[0] != row["first_bits"] or not np.isclose(bits.sum(), row["bits"], rtol=1e-12, atol=1e-12):
                raise ValueError(f"Token losses disagree with aggregate for {key}")
            rows[key] = bits
    if not rows:
        raise ValueError(f"Empty scores in {path}")
    return rows


def tokenizer_for(path: Path):
    """Load the exact tokenizer and normalization used to score this file."""
    with path.open() as stream:
        row = json.loads(next(stream))
    if row["stage"] == "qwen":
        repo, _, revision = row["checkpoint"].partition("@")
        if repo != f"Qwen/Qwen3.5-{row['size']}-Base" or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError(f"Expected a pinned Qwen checkpoint in {path}")
        tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        tok.backend_tokenizer.normalizer = None
        return tok
    return AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION)


def token_ends(tokenizer, target: str) -> np.ndarray:
    """Compute exclusive byte ends, even when BPE splits a single Unicode code point."""
    ids = encode(tokenizer, target)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    added = tokenizer.added_tokens_decoder
    pieces = [
        token.encode() if i in added else bytes(BYTE_VALUES[c] for c in token)
        for i, token in zip(ids, tokens, strict=True)
    ]
    if not pieces or not all(pieces) or b"".join(pieces) != target.encode():
        raise ValueError("Byte-level tokenizer failed to reconstruct the target")
    return np.cumsum([len(piece) for piece in pieces])


def _category(text: bytes, visible: int, end: int, recent: int, n: int) -> int:
    # Search only through the last common boundary. The current segment is unseen.
    match = text.rfind(text[end - n : end], 0, visible) if end >= n else -1
    if match < 0:
        return 0
    local = match >= recent
    extended = end >= 2 * n and text.find(text[end - 2 * n : end], recent if local else 0, visible) >= 0
    return (1 if local else 3) + int(extended)


def _span_ends(text: bytes, target: int, recent: int, n: int) -> np.ndarray:
    """Index the earliest full and recent match ends for every covered target byte."""
    ends = np.full((2, len(text) - target), len(text) + 1)
    for start in range(target, len(text) - n + 1):
        word = text[start : start + n]
        # Exclude the span itself. Each segment will apply its exact visibility cutoff.
        first = text.find(word, 0, start + n - 1)
        if first < 0:
            continue
        local = first if first >= recent else text.find(word, recent, start + n - 1)
        covered = ends[:, start - target : start - target + n]
        covered[0] = np.minimum(covered[0], first + n)
        if local >= 0:
            covered[1] = np.minimum(covered[1], local + n)
    return ends


def _document(
    ex: Example,
    condition: str,
    ngrams: tuple[int, ...],
    match: str,
    tokenizers: tuple,
    losses: list[dict[Key, np.ndarray]],
) -> np.ndarray:
    prompt, short = ex.prompts["full"].encode(), ex.prompts[condition].encode()
    if not prompt.endswith(short) or len(short) >= len(prompt):
        raise ValueError(f"Expected an exact shortened suffix for {ex.uid}")
    text = prompt + ex.target.encode()
    ends = [token_ends(tok, ex.target) for tok in tokenizers]
    stops = np.intersect1d(*ends, assume_unique=True)
    starts = np.r_[0, stops[:-1]]
    fields = [stops - starts]
    for boundaries, rows in zip(ends, losses, strict=True):
        first = np.searchsorted(boundaries, starts, side="right")
        for name in (condition, "full"):
            bits = rows[ex.source, ex.uid, name]
            if len(bits) != len(boundaries):
                raise ValueError(f"Tokenization differs from scores for {ex.source}/{ex.uid}")
            fields.append(np.add.reduceat(bits, first))
    result = np.empty((len(ngrams), len(ANCHORS), len(LEAVES), len(fields)))
    visible = len(prompt) + starts
    recent = len(prompt) - len(short)
    for i, n in enumerate(ngrams):
        spans = None
        if match == "span":
            spans = (_span_ends(text, len(prompt), recent, n), _span_ends(text, len(prompt), recent, 2 * n))
        for j, positions in enumerate((stops, starts + 1)):
            if spans is not None:
                full, local = spans[0][:, positions - 1] <= visible
                long_full, long_local = spans[1][:, positions - 1] <= visible
                labels = np.where(local, 1 + long_local, np.where(full, 3 + long_full, 0))
            else:
                endpoints = (len(prompt) + positions).tolist()
                labels = [_category(text, a, b, recent, n) for a, b in zip(visible.tolist(), endpoints, strict=True)]
            for k, values in enumerate(fields):
                result[i, j, :, k] = np.bincount(labels, weights=values, minlength=len(LEAVES))
    return result


@dataclass(frozen=True)
class Contribution:
    source: str
    condition: str
    match: str
    ngram: int
    anchor: str
    category: str
    documents: int
    byte_share: Estimate
    reference_gain: Estimate
    candidate_gain: Estimate
    gap: Estimate
    short_gap: Estimate
    full_gap: Estimate


def compare(
    corpus: Path,
    reference: Path,
    candidate: Path,
    tokenizers: tuple,
    *,
    sources: tuple[str, ...] = NATURAL,
    condition: str = "4k",
    ngrams: tuple[int, ...] = NGRAMS,
    match: str = "suffix",
) -> list[Contribution]:
    """Compare the same target bytes using paired document resampling within each source."""
    if not ngrams or min(ngrams) <= 0 or len(tokenizers) != 2:
        raise ValueError("Use two byte-level tokenizers and positive n-gram lengths")
    if match not in MATCHES:
        raise ValueError(f"Unknown match rule {match}")
    paths = (reference, candidate)
    left, right = [_select(path, [condition], sources) for path in paths]
    _check_corpus(corpus, left, [condition], sources, 0)
    _check_match(left, right)
    losses = [token_rows(path) for path in paths]
    with gzip.open(corpus, "rb") as stream:
        examples = [Example(**row) for row in map(json.loads, stream) if row["source"] in sources]
    samples, sizes = {}, {}
    for source in sources:
        docs = sorted((ex for ex in examples if ex.source == source), key=lambda ex: ex.uid)
        n = sizes[source] = len(docs)
        rng = np.random.default_rng([SEED, NATURAL.index(source)])
        counts = np.ones((RESAMPLES + 1, n))
        counts[1:] = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES)
        data = np.stack([_document(ex, condition, ngrams, match, tokenizers, losses) for ex in docs])
        lengths = np.array([len(ex.target.encode()) for ex in docs])[:, None]
        draws = (counts @ data.reshape(n, -1)) / (counts @ lengths)
        samples[source] = draws.reshape(len(counts), *data.shape[1:])
    if set(samples) == set(NATURAL):
        samples["natural"] = np.mean(list(samples.values()), axis=0)
        sizes["natural"] = len(examples)
    rows = []
    for source, sample in samples.items():
        for i, ngram in enumerate(ngrams):
            for j, anchor in enumerate(ANCHORS):
                for name, group in GROUPS.items():
                    share, rs, rf, cs, cf = sample[:, i, j, group, :].sum(axis=1).T
                    reference_gain, candidate_gain = rs - rf, cs - cf
                    metrics = (share, reference_gain, candidate_gain, candidate_gain - reference_gain, cs - rs, cf - rf)
                    estimates = [_estimate(x) for x in metrics]
                    rows.append(Contribution(source, condition, match, ngram, anchor, name, sizes[source], *estimates))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--condition", default="4k")
    parser.add_argument("--sources", nargs="+", choices=NATURAL, default=NATURAL)
    parser.add_argument("--ngrams", nargs="+", type=int, default=NGRAMS)
    parser.add_argument("--match", choices=MATCHES, default="suffix")
    args = parser.parse_args()
    tokenizers = tokenizer_for(args.reference), tokenizer_for(args.candidate)
    for row in compare(
        args.corpus,
        args.reference,
        args.candidate,
        tokenizers,
        sources=tuple(args.sources),
        condition=args.condition,
        ngrams=tuple(args.ngrams),
        match=args.match,
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
