# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Redistribute loss after distinct cues refer back to one distant passage.

Each cue uses the preceding text only. Matching these cues within a document
is retrospective and can depend on later cues. The measured continuation
outcomes are computed separately in return_audit. Tokens and masks stay fixed.
"""

import dataclasses
import hashlib
from collections import defaultdict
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

from .distant import PREFIX, DistantMatch, _document_pairs
from .tail import _predictor_ranges

DISTANCE = 65_536
BAND = 32_768
PASSAGE = 2_048
CUE = 512
GAP = 16
SPACING = 16
BLOCK = 128
SHIFT = 0.5
SEED = b"passage169-v1"
RECIPE = (SEED.decode(), PREFIX, DISTANCE, BAND, PASSAGE, CUE, GAP, SPACING, BLOCK, SHIFT)
DENSITY_SEED = b"passage169-v2"
EIGHTHS = 8
MIN_STARTS = 2
# Within one ranking, no other cue window may overlap a scored block.
STRIDE = (CUE + GAP + BLOCK - 1) // BLOCK + 1
DENSITY_RECIPE = (
    DENSITY_SEED.decode(),
    PREFIX,
    DISTANCE,
    BAND,
    PASSAGE,
    CUE,
    GAP,
    BLOCK,
    SHIFT,
    STRIDE,
    EIGHTHS,
    MIN_STARTS,
)


class Match(StrEnum):
    REGION = "region"
    DENSITY = "density"


class Arm(StrEnum):
    RETURN = "return"
    PLACEBO = "placebo"


@dataclass(frozen=True)
class Pair:
    """First predictors, boosted by coin flip in the placebo.

    For the density audit the two slots hold the dense and sparse blocks respectively.
    """

    coherent: int
    dispersed: int
    placebo_coherent: bool

    def high(self, arm: Arm) -> int:
        return self.coherent if arm == Arm.RETURN or self.placebo_coherent else self.dispersed


@dataclass(frozen=True)
class Plan:
    pairs: tuple[Pair, ...]
    eligible_coherent: int
    eligible_dispersed: int
    # First token of each distant four-gram, and of each distinct run.
    hits: np.ndarray
    onsets: np.ndarray
    passages: np.ndarray


def _evidence(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index maximal runs of distant-only four-grams by their first tokens."""
    # _document_pairs reserves a successor. Include the last real token as
    # evidence for the audit by appending an unused slot outside every prefix.
    prior, current = _document_pairs(np.append(tokens, np.int32(0)), DistantMatch.PREFIX, DISTANCE)
    previous = np.full(len(tokens), -1, dtype=np.int32)
    previous[current] = prior
    hits = np.flatnonzero(previous >= 0)
    starts = hits[previous[hits - 1] < 0]
    old = previous[starts]
    # Even when a recent duplicate hid the preceding four-gram, reject
    # extensions of the old passage if the preceding token is identical.
    keep = (old < PREFIX) | (tokens[np.maximum(old - PREFIX, 0)] != tokens[starts - PREFIX])
    return hits - (PREFIX - 1), starts[keep] - (PREFIX - 1), (old[keep] - (PREFIX - 1)) // PASSAGE


def cue_bounds(onsets: np.ndarray, predictors) -> tuple[np.ndarray, np.ndarray]:
    """Locate complete four-grams in the 512-token cue before the 16-token guard."""
    stop = predictors + 1 - GAP
    return np.searchsorted(onsets, stop - CUE), np.searchsorted(onsets, stop - PREFIX + 1)


def _coherent(positions: np.ndarray, regions: np.ndarray) -> bool | None:
    if positions[-1] - positions[0] < SPACING:
        return None
    first = {}
    for t, region in zip(positions, regions, strict=True):
        if t - first.setdefault(region, t) >= SPACING:
            return True
    # A close repetition inside one old region is ambiguous.
    return False if len(first) == len(positions) else None


def _density_pairs(lo: int, blocks, counts, totals, eligible, order, flip) -> tuple[list[Pair], int, int]:
    """Pair extreme eighths by run starts in equally long cues, breaking ties by seeded order."""
    # Only these complete cues have all 509 four-gram positions beyond the distance threshold.
    available = eligible & (blocks >= DISTANCE + CUE + GAP)
    groups = defaultdict(list)
    for i in order[available[order]]:
        groups[blocks[i] // BAND, i % STRIDE, totals[i]].append(i)
    pairs = []
    dense: int = 0
    sparse: int = 0
    for members in groups.values():
        members.sort(key=counts.__getitem__)
        n = len(members) // EIGHTHS
        sparse += n
        for k in range(n):
            i, j = members[-1 - k], members[k]
            if counts[i] >= MIN_STARTS:
                dense += 1
                if counts[i] > counts[j]:
                    pairs.append(Pair(lo + int(blocks[i]), lo + int(blocks[j]), bool(flip[i])))
    return pairs, dense, sparse


def plan(example: GrugLmExample, *, match: Match = Match.REGION) -> Plan:
    """Match supervised blocks by document, age and weight. Region matching also fixes cue count."""
    if not isinstance(match, Match):
        raise ValueError("Unknown passage matching rule")
    tokens, weights = np.asarray(example.tokens), np.asarray(example.loss_weight)
    if np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("Expected finite nonnegative training weights")
    starts, stops = _predictor_ranges(example)
    empty = np.empty(0, dtype=np.int32)
    hits, onsets, passages = [empty], [empty], [empty]
    pairs = []
    coherent = dispersed = 0
    for index in np.flatnonzero(stops - starts >= DISTANCE + BLOCK):
        lo, hi = int(starts[index]), int(stops[index])
        doc = tokens[lo : hi + 1]
        matches, pos, regions = _evidence(doc)
        hits.append(matches + lo)
        onsets.append(pos + lo)
        passages.append(regions)

        blocks = np.arange(DISTANCE, hi - lo - BLOCK + 1, BLOCK)
        a, b = cue_bounds(pos, blocks)
        loss = weights[lo + DISTANCE : lo + DISTANCE + len(blocks) * BLOCK].reshape(-1, BLOCK)
        supervised = np.all(loss > 0, axis=1)
        totals = loss.sum(axis=1, dtype=np.float64)
        # Use only the start of this document so restarts, layout and packed neighbors do not matter.
        salt = DENSITY_SEED if match == Match.DENSITY else SEED
        seed = hashlib.blake2b(doc[:64].astype("<i4", copy=False).tobytes(), person=salt, digest_size=16).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed, "little")))
        flip = rng.integers(2, size=len(blocks))
        order = rng.permutation(len(blocks))
        if match == Match.DENSITY:
            selected, high, low = _density_pairs(lo, blocks, b - a, totals, supervised, order, flip)
            pairs.extend(selected)
            coherent += high
            dispersed += low
            continue
        groups = defaultdict(lambda: ([], []))
        eligible = (b - a >= 2) & supervised
        for i in order[eligible[order]]:
            window = slice(a[i], b[i])
            same = _coherent(pos[window], regions[window])
            if same is not None:
                groups[blocks[i] // BAND, b[i] - a[i], totals[i]][int(same)].append(i)

        for controls, returns in groups.values():
            coherent += len(returns)
            dispersed += len(controls)
            for i in returns:
                # The earlier scored block must not supply its partner's cues.
                for k in range(len(controls) - 1, -1, -1):
                    j = controls[k]
                    if abs(blocks[i] - blocks[j]) >= BLOCK + CUE + GAP:
                        pairs.append(Pair(lo + int(blocks[i]), lo + int(blocks[j]), bool(flip[i])))
                        controls.pop(k)
                        break
    return Plan(
        tuple(pairs), coherent, dispersed, np.concatenate(hits), np.concatenate(onsets), np.concatenate(passages)
    )


def weights_for(weights: np.ndarray, pairs: tuple[Pair, ...], arm: Arm) -> np.ndarray:
    """Move half a block's loss mass within each matched pair."""
    if not isinstance(arm, Arm):
        raise ValueError("Unknown passage-return arm")
    result = weights.copy()
    for pair in pairs:
        high = pair.high(arm)
        for start in (pair.coherent, pair.dispersed):
            result[start : start + BLOCK] *= 1 + SHIFT if start == high else 1 - SHIFT
    return result


def reweight_example(example: GrugLmExample, *, arm: Arm, match: Match = Match.REGION) -> GrugLmExample:
    """Apply the policy on the data-loader CPU without changing positions or labels."""
    pairs = plan(example, match=match).pairs
    if not pairs:
        return example
    adjusted = weights_for(np.asarray(example.loss_weight), pairs, arm)
    return dataclasses.replace(example, loss_weight=jax.device_put(adjusted, example.loss_weight.sharding))


@dataclass(frozen=True, kw_only=True)
class _ReturnDataConfig(LmDataConfig):
    arm: Arm
    match: Match

    def _train_sets_and_caches(
        self, Pos: Axis, *, initial_batch_size: int | None = None, key: PRNGKeyArray
    ) -> tuple[dict[str, AsyncDataset[GrugLmExample]], dict[str, TreeCache[dict]]]:
        datasets, caches = super()._train_sets_and_caches(Pos, initial_batch_size=initial_batch_size, key=key)
        return {name: ds.map(reweight_example, arm=self.arm, match=self.match) for name, ds in datasets.items()}, caches


def with_passage_return(data: LmDataConfig, *, arm: Arm, match: Match = Match.REGION) -> LmDataConfig:
    """Attach a policy after the original train/validation split, shuffle and epoch slicing."""
    if not data.block_cross_document_attention:
        raise ValueError("Passage returns require document boundaries")
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(LmDataConfig)}
    return _ReturnDataConfig(**fields, arm=arm, match=match)
