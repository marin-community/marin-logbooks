# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Move an existing first mention to a different distance from its second mention.

Use pairs of word starts in a single packed document. Require different
predecessors and a shared uncommon cue inside both left contexts. Select
retrospectively on training labels. Both rotations permute the same three
passages. The second mention and its recent history stay in place.
"""

import dataclasses
import hashlib
import string
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import jax
import numpy as np
from haliax import Axis
from jaxtyping import PRNGKeyArray
from levanter.data.dataset import AsyncDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.store.cache import TreeCache

from .relabel import word_classes
from .tail import _predictor_ranges

PASSAGE = 128
OFFSET = 96
RECENT = 4096
HISTORY = 65_536
NEAR = (8192, 32768)
FAR = (81920, 163840)
MAX_CUE_COUNT = 64
ATTEMPTS = 24
SEED = b"displace169-v1"
HALVE = 38
# Three passages, each with two masked joins and 38 half-weight interiors.
EXTRA = 3 * (2 + HALVE // 2)
DOSE_LIMIT = 0.01
SEPARATORS = string.whitespace + string.punctuation + "ĠĊĉ"
MOVE_PILOTS = {
    ("d768", "far"): "cg169-d768-262k-x16-64-direct65-inherit-move-far-fb8eb1c5",
    ("d768", "near"): "cg169-d768-262k-x16-64-direct65-inherit-move-near-a10eb2a9",
    ("d1024", "far"): "cg169-d1024-262k-x16-64-direct65-inherit-move-far-39f89934",
    ("d1024", "near"): "cg169-d1024-262k-x16-64-direct65-inherit-move-near-968127f6",
    ("d1536", "far"): "cg169-d1536-262k-x16-64-direct65-inherit-move-far-2031526b",
    ("d1536", "near"): "cg169-d1536-262k-x16-64-direct65-inherit-move-near-e2c9af77",
    ("d2048", "far"): "cg169-d2048-262k-x16-64-direct65-inherit-move-far-gb200-8dc078fd",
    ("d2048", "near"): "cg169-d2048-262k-x16-64-direct65-inherit-move-near-gb200-ad2be677",
}
RECIPE = (
    SEED.decode(),
    PASSAGE,
    OFFSET,
    RECENT,
    NEAR,
    FAR,
    MAX_CUE_COUNT,
    ATTEMPTS,
    HALVE,
    EXTRA,
    DOSE_LIMIT,
    SEPARATORS,
)


class Arm(StrEnum):
    FAR = "far"
    NEAR = "near"


class NearWindow(StrEnum):
    ORIGINAL = "original"
    RECENT64 = "recent64"

    @property
    def band(self) -> tuple[int, int]:
        # The old label is OFFSET tokens into its passage. Even the leftmost
        # token must be visible at 64K, and the right edge must precede 4K.
        return NEAR if self == NearWindow.ORIGINAL else (RECENT + PASSAGE, HISTORY - OFFSET)

    @property
    def recipe(self) -> tuple:
        return RECIPE if self == NearWindow.ORIGINAL else (*RECIPE, self.value, self.band)


@dataclass(frozen=True)
class Pieces:
    """Marin BPE piece types used to select likely first tokens of words or identifiers."""

    kind: np.ndarray
    starts_separator: np.ndarray
    ends_separator: np.ndarray
    special: np.ndarray


def piece_table(vocab: dict[str, int], special_ids: Sequence[int]) -> Pieces:
    """Recognize three or more ASCII letters with a space, underscore or explicit left boundary."""
    classes = word_classes(vocab, special_ids)
    kind = (classes + 2) // 3  # 0 other, 1 bare, 2 space, 3 underscore
    start, end, special = (np.zeros(len(kind), dtype=bool) for _ in range(3))
    for text, idx in vocab.items():
        if text:
            start[idx] = text[0] in SEPARATORS
            end[idx] = text[-1] in SEPARATORS
    special[list(special_ids)] = True
    return Pieces(kind, start, end, special)


@dataclass(frozen=True)
class Move:
    source: int
    near: int
    far: int
    query: int  # token index of the second mention, predicted at query - 1
    cue: int  # shared token ID


@dataclass(frozen=True)
class Plan:
    moves: tuple[Move, ...]
    counts: Counter[str]
    near_window: NearWindow


def _slot(
    rng: np.random.Generator,
    tokens: np.ndarray,
    blocked: np.ndarray,
    source: int,
    query: int,
    cue: int,
    band: tuple[int, int],
) -> int | None:
    """Find a supervised filler passage without the cue or a collision with the source."""
    lower, upper = band
    for gap in rng.integers(lower, min(query - OFFSET - 1, upper) + 1, size=ATTEMPTS):
        slot = query - int(gap) - OFFSET
        if abs(slot - source) <= PASSAGE + 1 or blocked[slot - 1 : slot + PASSAGE + 1].any():
            continue
        if not np.any(tokens[slot : slot + PASSAGE] == cue):
            return slot
    return None


def _document(
    tokens: np.ndarray,
    weights: np.ndarray,
    pieces: Pieces,
    lo: int,
    counts: Counter[str],
    queries: set[bytes],
    near_band: tuple[int, int],
) -> list[Move]:
    # Exactly two occurrences in this document guarantee that the same
    # target cannot survive in an unrelated filler or third, recent mention.
    if tokens.min() < 0 or tokens.max() >= len(pieces.kind):
        raise ValueError("Out-of-vocabulary training tokens")
    frequencies = np.bincount(tokens)
    positions = np.flatnonzero(frequencies[tokens] == 2)
    paired = positions[np.argsort(tokens[positions], kind="stable")].reshape(-1, 2)
    first, second = paired.T
    gap = second - first
    eligible = (
        (second > FAR[0] + OFFSET)
        & (second + 1 < len(tokens))
        & (gap >= near_band[0])
        & (gap <= near_band[1])
        & (weights[second - 1] == 1)
        & (tokens[first - 1] != tokens[second - 1])
    )
    counts["gap_pairs"] += int(eligible.sum())
    if not eligible.any():
        return []
    kind = pieces.kind[tokens]
    eligible &= kind[second] > 0
    counts["letter_pairs"] += int(eligible.sum())
    word = (kind >= 2) | ((kind == 1) & np.r_[False, pieces.ends_separator[tokens[:-1]]])
    eligible &= word[first] & word[second]
    counts["word_start_pairs"] += int(eligible.sum())
    cues = np.where(word & (frequencies[tokens] <= MAX_CUE_COUNT), tokens, -1)
    salt = hashlib.blake2b(tokens, digest_size=8, person=SEED).digest()
    rng = np.random.default_rng(int.from_bytes(salt, "little"))
    limit = int(weights[:-1].sum(dtype=np.float64) * DOSE_LIMIT / EXTRA)
    blocked = pieces.special[tokens] | (weights != 1)
    reserved = np.zeros(len(tokens), dtype=bool)
    moves = []
    for p, q in rng.permutation(paired[eligible]):
        source, query = int(p) - OFFSET, int(q)
        shared = np.intersect1d(cues[source : p - 1], cues[query - OFFSET : query - 1])
        shared = shared[shared >= 0]
        if not shared.size:
            continue
        counts["linked_pairs"] += 1
        if len(moves) >= limit or reserved[query - RECENT : query + 2].any():
            continue
        if blocked[source - 1 : source + PASSAGE + 1].any():
            continue
        key = tokens[query - RECENT : query].tobytes()
        if key in queries:
            continue
        cue = int(shared[np.argmin(frequencies[shared])])
        near = _slot(rng, tokens, blocked, source, query, cue, near_band)
        far = _slot(rng, tokens, blocked, source, query, cue, FAR)
        if near is None or far is None or np.array_equal(tokens[near : near + PASSAGE], tokens[far : far + PASSAGE]):
            continue
        queries.add(key)
        moves.append(Move(lo + source, lo + near, lo + far, lo + query, cue))
        for start in (source, near, far):
            reserved[start - 1 : start + PASSAGE + 1] = True
        reserved[query - RECENT : query + 2] = True
        blocked |= reserved
    return moves


def plan(row: GrugLmExample, pieces: Pieces, *, near_window: NearWindow = NearWindow.ORIGINAL) -> Plan:
    """Choose a reproducible set of disjoint passage rotations using only training text."""
    if row.attn_mask.segment_ids is None:
        raise ValueError("Displacement requires packed document boundaries")
    tokens = np.ascontiguousarray(row.tokens, dtype="<i4")
    weights = np.asarray(row.loss_weight)
    if np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("Expected finite nonnegative training weights")
    moves, counts, queries = [], Counter(), set()
    starts, stops = _predictor_ranges(row)
    for i in np.flatnonzero(stops - starts > FAR[0] + OFFSET + 1):
        lo, end = int(starts[i]), int(stops[i]) + 1
        moves.extend(_document(tokens[lo:end], weights[lo:end], pieces, lo, counts, queries, near_window.band))
    return Plan(tuple(moves), counts, near_window)


def transform(row: GrugLmExample, selected: Plan, arm: Arm) -> GrugLmExample:
    """Rotate all three passages and move exactly 63 units of loss per query in both arms."""
    if not isinstance(arm, Arm):
        raise ValueError("Unknown displacement arm")
    if not selected.moves:
        return row
    original = np.asarray(row.tokens)
    tokens = original.copy()
    weights = np.asarray(row.loss_weight).copy()
    for move in selected.moves:
        order = (move.source, move.far, move.near) if arm == Arm.FAR else (move.source, move.near, move.far)
        for src, dst in zip(order, (*order[1:], order[0]), strict=True):
            tokens[dst : dst + PASSAGE] = original[src : src + PASSAGE]
            weights[dst - 1] = weights[dst + PASSAGE - 1] = 0
            weights[dst : dst + HALVE] *= 0.5
        weights[move.query - 1] += EXTRA
    return dataclasses.replace(
        row,
        tokens=jax.device_put(tokens, row.tokens.sharding),
        loss_weight=jax.device_put(weights, row.loss_weight.sharding),
    )


def displace_example(
    row: GrugLmExample, *, pieces: Pieces, arm: Arm, near_window: NearWindow = NearWindow.ORIGINAL
) -> GrugLmExample:
    """Apply the same deterministic plan at training time and during CPU preflight."""
    return transform(row, plan(row, pieces, near_window=near_window), arm)


@dataclass(frozen=True, kw_only=True)
class _DisplacementData(LmDataConfig):
    arm: Arm
    near_window: NearWindow

    def _train_sets_and_caches(
        self, Pos: Axis, *, initial_batch_size: int | None = None, key: PRNGKeyArray
    ) -> tuple[dict[str, AsyncDataset[GrugLmExample]], dict[str, TreeCache[dict]]]:
        datasets, caches = super()._train_sets_and_caches(Pos, initial_batch_size=initial_batch_size, key=key)
        tokenizer = self.the_tokenizer
        pieces = piece_table(tokenizer.get_vocab(), tokenizer.all_special_ids)
        return {
            name: ds.map(displace_example, pieces=pieces, arm=self.arm, near_window=self.near_window)
            for name, ds in datasets.items()
        }, caches


def with_displacement(data: LmDataConfig, *, arm: Arm, near_window: NearWindow = NearWindow.ORIGINAL) -> LmDataConfig:
    """Attach after shuffling, epoch slicing and separation of the validation split."""
    if not data.block_cross_document_attention:
        raise ValueError("Displacement requires document-level attention")
    fields = {f.name: getattr(data, f.name) for f in dataclasses.fields(LmDataConfig)}
    return _DisplacementData(**fields, arm=arm, near_window=near_window)
