# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Swap the distances of a verbatim training excerpt and an earlier distractor.

Choose targets on a fixed grid phased by the start of each packed document.
Exclude a passage if its opening 32 tokens occur entirely before it in that
document. The novelty test does not inspect the 96 continuation tokens.
The far and near arms preserve every original target in the repeated passage
and its last 4K tokens. Both replace the same two slots, mask those labels
and both exit seams, and put exactly that mass on the original targets.
Only the original excerpt is deliberately made visible ahead of its natural
position. The distractor already precedes both slots.
"""

import dataclasses
import hashlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import jax
import numpy as np
from haliax import Axis
from jaxtyping import PRNGKeyArray
from levanter.data.dataset import AsyncDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.store.cache import TreeCache

from .displacement import ATTEMPTS, FAR, NEAR, PASSAGE, RECENT
from .displacement import Arm as Arm
from .tail import _predictor_ranges

LENGTH = 262_144
START = 100 * 1024
SPACING = 12 * 1024
SEED = b"replay-span-169"
BOOST = 1 + 2 * (PASSAGE + 1) / PASSAGE
CUE = 32
REPLAY_RECIPE = (SEED.decode(), LENGTH, START, SPACING, PASSAGE, RECENT, NEAR, FAR, ATTEMPTS, BOOST, "novel-prefix", CUE)


@dataclass(frozen=True)
class Event:
    """Absolute token starts of the four excerpts in one packed training row."""

    source: int
    near: int
    far: int
    distractor: int


@dataclass(frozen=True)
class Plan:
    events: tuple[Event, ...]
    counts: Counter[str]


def _region(start: int) -> slice:
    return slice(start - 1, start + PASSAGE + 1)


def _prior_cue(document: bytes, source: int) -> bool:
    """Search a packed int32 document for an earlier token-aligned copy of the cue."""
    width = np.dtype("<i4").itemsize
    stop = source * width
    cue = document[stop : stop + CUE * width]
    start = 0
    while (match := document.find(cue, start, stop)) >= 0:
        if match % width == 0:
            return True
        start = match + (-match % width)
    return False


def _document(
    tokens: np.ndarray,
    blocked: np.ndarray,
    lo: int,
    end: int,
    counts: Counter[str],
    copied: set[bytes],
) -> list[Event]:
    salt = hashlib.blake2b(tokens[lo : lo + PASSAGE], digest_size=8, person=SEED).digest()
    rng = np.random.default_rng(int.from_bytes(salt, "little"))
    sources = range(lo + START + int(rng.integers(SPACING)), end - PASSAGE, SPACING)
    counts["eligible_fragments"] += 1
    counts["candidates"] += len(sources)
    valid = {s for s in sources if not blocked[_region(s)].any()}
    counts["invalid_source"] += len(sources) - len(valid)
    # Protect every recent history before placing even the first replay.
    for source in sources:
        blocked[source - RECENT : source + PASSAGE + 1] = True

    document = tokens[lo:end].tobytes()
    events = []
    for source in sources:
        # Spend the same random draws even when a source must be skipped.
        # Keep the seed prefix intact and leave 4K between distractor and far.
        max_far = min(FAR[1], source - lo - RECENT - 2 * PASSAGE - 1)
        near_slots = source - rng.integers(NEAR[0], NEAR[1] + 1, size=ATTEMPTS)
        far_slots = source - rng.integers(FAR[0], max_far + 1, size=ATTEMPTS)
        donors = rng.integers(lo + PASSAGE + 1, far_slots - RECENT - PASSAGE + 1)
        if source not in valid:
            continue
        key = tokens[source : source + PASSAGE].tobytes()
        if key in copied:
            counts["duplicate_source"] += 1
            continue
        for slots in zip(near_slots, far_slots, donors, strict=True):
            near, far, donor = map(int, slots)
            if any(blocked[_region(r)].any() for r in (near, far, donor)):
                continue
            other = tokens[donor : donor + PASSAGE].tobytes()
            if other == key or other in copied:
                continue
            # Reserve the same slots even for an excluded cue, preserving
            # all later pairs and the original draw order.
            copied.update((key, other))
            for r in (near, far, donor):
                blocked[_region(r)] = True
            if _prior_cue(document, source - lo):
                counts["prior_cue"] += 1
            else:
                events.append(Event(source, near, far, donor))
            break
        else:
            counts["no_slots"] += 1
    counts["events"] += len(events)
    return events


def plan(row: GrugLmExample, special_ids: Sequence[int]) -> Plan:
    """Select disjoint training-only events before choosing an arm or checking evaluation overlap."""
    mask = row.attn_mask
    if (
        row.tokens.ndim != 1
        or row.loss_weight.shape != row.tokens.shape
        or mask.segment_ids is None
        or not np.array_equal(*mask.segment_ids)
        or not mask.is_causal
        or mask.sliding_window is not None
        or mask.fa4_bounds is not None
        or mask.context_halo is not None
    ):
        raise ValueError("Expected a packed, unsharded causal training row")
    starts, stops = _predictor_ranges(row)
    eligible = np.flatnonzero(stops - starts >= START + PASSAGE)
    if not len(eligible):
        return Plan((), Counter())
    tokens = np.ascontiguousarray(row.tokens, dtype="<i4")
    weights = np.asarray(row.loss_weight)
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Expected finite nonnegative loss weights")
    blocked = (weights != 1) | np.isin(tokens, special_ids)
    events, counts, copied = [], Counter(), set()
    for i in eligible:
        events.extend(_document(tokens, blocked, int(starts[i]), int(stops[i]) + 1, counts, copied))
    return Plan(tuple(events), counts)


def transform(row: GrugLmExample, selected: Plan, arm: Arm) -> GrugLmExample:
    """Replay the selected original spans at one distance and the distractors at the other."""
    if not isinstance(arm, Arm):
        raise ValueError("Unknown replay arm")
    if not selected.events:
        return row
    original = np.asarray(row.tokens)
    tokens = original.copy()
    weights = np.asarray(row.loss_weight).copy()
    for event in selected.events:
        copy, other = (event.far, event.near) if arm == Arm.FAR else (event.near, event.far)
        for start, dest in ((event.source, copy), (event.distractor, other)):
            tokens[dest : dest + PASSAGE] = original[start : start + PASSAGE]
            # Predictor i scores token i+1. Mask all inserted labels plus
            # the prediction from the last inserted token into original text.
            weights[dest - 1 : dest + PASSAGE] = 0
        weights[event.source - 1 : event.source + PASSAGE - 1] = BOOST
    return dataclasses.replace(
        row,
        tokens=jax.device_put(tokens, row.tokens.sharding),
        loss_weight=jax.device_put(weights, row.loss_weight.sharding),
    )


def _apply(row: GrugLmExample, *, special_ids: Sequence[int], arm: Arm) -> GrugLmExample:
    return transform(row, plan(row, special_ids), arm)


@dataclass(frozen=True, kw_only=True)
class _ReplayData(LmDataConfig):
    arm: Arm

    def _train_sets_and_caches(
        self, Pos: Axis, *, initial_batch_size: int | None = None, key: PRNGKeyArray
    ) -> tuple[dict[str, AsyncDataset[GrugLmExample]], dict[str, TreeCache[dict]]]:
        if Pos.size != LENGTH:
            raise ValueError("Span replay requires 262K training")
        datasets, caches = super()._train_sets_and_caches(Pos, initial_batch_size=initial_batch_size, key=key)
        special = tuple(self.the_tokenizer.all_special_ids)
        return {k: ds.map(_apply, special_ids=special, arm=self.arm) for k, ds in datasets.items()}, caches


def with_replay_spans(data: LmDataConfig, *, arm: Arm) -> LmDataConfig:
    """Apply stateless replay after the training split, packing and shuffle."""
    if not data.block_cross_document_attention or not isinstance(arm, Arm):
        raise ValueError("Choose a replay arm on document-masked data")
    fields = {f.name: getattr(data, f.name) for f in dataclasses.fields(LmDataConfig)}
    return _ReplayData(**fields, arm=arm)
