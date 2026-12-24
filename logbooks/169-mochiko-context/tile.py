# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rotate unrelated 64 Ki-token distractors in a single optimizer batch.

A terminal 128 Ki-token tile from one document contains D64 P24 Z4 Q36.
Near places another document's D before P. Far places the very same D
between P and Z. Hence all of P is within 64K of every Q target in near
and outside in far. The true bridge Z and every Q target stay put. The
remainder of the packed row cannot attend to the isolated tile.
"""

import dataclasses
import hashlib
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import jax
import numpy as np
from haliax import Axis
from jaxtyping import PRNGKeyArray
from levanter.data.mixture import MixtureDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.schedule import BatchSchedule

from .chunk_boundary import PERIODIC_BATCH as BATCH
from .curriculum import assignments
from .tail import _predictor_ranges

LENGTH = 262_144
DISTRACTOR = 65_536
PASSAGE = 24 * 1024
BRIDGE = 4096
QUERY = 36 * 1024
TILE = DISTRACTOR + PASSAGE + BRIDGE + QUERY
STRIDE = math.gcd(DISTRACTOR, PASSAGE)
SEED = "terminal-tile-v1"
RECIPE = (SEED, BATCH, LENGTH, DISTRACTOR, PASSAGE, BRIDGE, QUERY, STRIDE)


class Arm(StrEnum):
    FAR = "far"
    NEAR = "near"


@dataclass(frozen=True)
class Tile:
    slot: int
    start: int


@dataclass(frozen=True)
class Plan:
    candidates: tuple[Tile, ...]
    pairs: tuple[tuple[Tile, Tile], ...]  # recipient, donor


def _tile(slot: int, row: GrugLmExample) -> Tile | None:
    mask = row.attn_mask
    if (
        row.tokens.shape != (LENGTH,)
        or row.loss_weight.shape != row.tokens.shape
        or mask.segment_ids is None
        or not mask.is_causal
        or mask.sliding_window is not None
        or mask.fa4_bounds is not None
        or mask.context_halo is not None
        or not np.array_equal(*mask.segment_ids)
    ):
        raise ValueError("Require ordinary 262K packed causal rows before context sharding")
    weights = np.asarray(row.loss_weight)
    starts, stops = _predictor_ranges(row)
    lengths = stops + 1 - starts
    for index in sorted(np.flatnonzero(lengths >= TILE), key=lambda i: -lengths[i]):
        end = int(stops[index]) + 1
        # Every internal next-token label must have unit weight before editing.
        if np.all(weights[end - TILE : end - 1] == 1):
            return Tile(slot, end - TILE)
    return None


def plan(names: Sequence[str], rows: Sequence[GrugLmExample], *, update: int) -> Plan:
    """Build a maximal cycle cover between distinct Harrier cells within an update."""
    if len(names) != BATCH or len(rows) != BATCH:
        raise ValueError("Tile rotation requires a complete 16-row optimizer batch")
    candidates = tuple(t for i, row in enumerate(rows) if (t := _tile(i, row)) is not None)
    groups: dict[str, list[Tile]] = defaultdict(list)
    for tile in candidates:
        groups[names[tile.slot].partition("/")[0]].append(tile)
    if len(groups) < 2:
        return Plan(candidates, ())

    def priority(tag: str) -> bytes:
        return hashlib.sha256(f"{SEED}/{update}/{tag}".encode()).digest()

    # At most half the participating rows can have any given cell. Truncate
    # only the dominant group if necessary. Rotating the contiguous groups
    # by the largest retained group size separates every donor from its cell.
    ordered: list[Tile] = []
    shift = 0
    for name in sorted(groups, key=priority):
        group = sorted(groups[name], key=lambda t: priority(str(t.slot)))
        retained = group[: len(candidates) - len(group)]
        shift = max(shift, len(retained))
        ordered.extend(retained)
    if priority("orientation")[0] & 1:
        shift = -shift
    donors = ordered[shift:] + ordered[:shift]
    return Plan(candidates, tuple(zip(ordered, donors, strict=True)))


def rotate(rows: Sequence[GrugLmExample], tile: Tile, donor: Tile, *, arm: Arm) -> GrugLmExample:
    """Use a fixed-shape device transfer after host slicing, even for unaligned document starts."""
    row = rows[tile.slot]
    original = np.asarray(row.tokens)
    start = tile.start
    bridge = start + DISTRACTOR + PASSAGE
    end = start + TILE
    tokens = original.copy()
    d = np.asarray(rows[donor.slot].tokens)[donor.start : donor.start + DISTRACTOR]
    p = original[start + DISTRACTOR : bridge]
    if arm == Arm.FAR:
        tokens[start : start + PASSAGE] = p
        tokens[start + PASSAGE : bridge] = d
    elif arm == Arm.NEAR:
        tokens[start : start + DISTRACTOR] = d
    else:
        raise ValueError("Unknown tile arm")

    # Zero every 8K piece end in D and P, moving its mass to the previous
    # predictor. This masks both possible joins while preserving identical
    # loss vectors by position AND by original token across both rotations.
    weights = np.array(row.loss_weight)
    weights[start + STRIDE - 1 : bridge : STRIDE] = 0
    weights[start + STRIDE - 2 : bridge - 1 : STRIDE] = 2
    # Mask any supervised exterior jumps. Use two internal Z predictors for
    # the compensation, keeping all Q targets (including Q[0]) untouched.
    if start:
        weights[bridge] += weights[start - 1]
        weights[start - 1] = 0
    weights[bridge + 1] += weights[end - 1]
    weights[end - 1] = 0

    segments = row.attn_mask.segment_ids
    assert segments is not None
    ids = np.array(segments[0])
    if start and ids[start] == ids[start - 1]:
        tail = ids[start:]
        tail[tail >= 0] += 1
    mask = row.attn_mask.with_segment_ids(jax.device_put(ids, segments[0].sharding))
    return dataclasses.replace(
        row,
        tokens=jax.device_put(tokens, row.tokens.sharding),
        loss_weight=jax.device_put(weights, row.loss_weight.sharding),
        attn_mask=mask,
    )


class _TileMixture(MixtureDataset[GrugLmExample]):
    def __init__(self, base: MixtureDataset[GrugLmExample], *, arm: Arm):
        super().__init__(
            datasets=base.datasets,
            weights=base.weight_stages,
            block_size=base.block_size,
            key=base.key,
            first_index=base.first_index,
            stop_strategy=base.stop_strategy,
            randomize_blocks=base.randomize_blocks,
        )
        if len(self.weight_stages) != 1 or self.sequence_counts_before_block(1) != base.sequence_counts_before_block(1):
            raise ValueError("Tile rotation requires an unchanged single-stage mixture")
        self.arm = arm

    async def get_batch(self, indices: Sequence[int]) -> Sequence[GrugLmExample]:
        # A host may request a strided subset of one or more optimizer steps.
        # Recover the same donors for every read, including a single-row retry.
        requested: dict[int, set[int]] = defaultdict(set)
        for index in indices:
            update, slot = divmod(self._relative_index(index), BATCH)
            requested[update].add(slot)
        output: dict[int, GrugLmExample] = {}
        for update, slots in requested.items():
            offset = update * BATCH
            start = self.first_readable_index() + offset
            rows = await super().get_batch(range(start, start + BATCH))
            names = [self.dataset_index[int(i)] for i in assignments(self, offset, offset + BATCH) >> 16]
            mapping = {t.slot: (t, d) for t, d in plan(names, rows, update=update).pairs}
            for slot in slots:
                output[start + slot] = rotate(rows, *mapping[slot], arm=self.arm) if slot in mapping else rows[slot]
        return [output[index] for index in indices]

    async def getitem_async(self, index: int) -> GrugLmExample:
        return (await self.get_batch([index]))[0]


@dataclass(frozen=True, kw_only=True)
class _TileData(LmDataConfig):
    tile_arm: Arm

    def train_mixture(
        self, Pos: Axis, batch_schedule: BatchSchedule, *, key: PRNGKeyArray
    ) -> MixtureDataset[GrugLmExample]:
        if self.prior_context_phases or self.mixture_start_step is None or Pos.size != LENGTH:
            raise ValueError("Require a fresh 262K training stream at the 65K handoff")
        if any(segment.value != BATCH for segment in batch_schedule.segments):
            raise ValueError("Require exactly 16 rows per optimizer update")
        return _TileMixture(super().train_mixture(Pos, batch_schedule, key=key), arm=self.tile_arm)


def with_tiles(data: LmDataConfig, *, arm: Arm) -> LmDataConfig:
    """Rotate distractors in training batches, leaving validation and packing unchanged."""
    if not data.block_cross_document_attention:
        raise ValueError("Tile rotation requires document masks")
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(LmDataConfig)}
    return _TileData(**fields, tile_arm=arm)
