# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fixed input boundaries on the 262K mixture, applied after packing and loss masking.

An input at i predicts token i+1. The predictor just before a cut still scores
the first token after it. The predictor at the cut starts with one visible key.
Grug uses segment IDs for attention, global query scaling and short convolution.
Local RoPE keeps its original row positions. This intervention preserves nominal
tokens and the optimizer clock, though attention work and routing may change.
"""

import dataclasses
from collections.abc import Sequence

import jax
import numpy as np
from haliax import Axis
from jaxtyping import PRNGKeyArray
from levanter.data.dataset import AsyncDataset
from levanter.data.mixture import MixtureDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.schedule import BatchSchedule
from levanter.store.cache import TreeCache

CUT_PILOTS = {
    "d768": "cg169-d768-262k-x16-64-direct65-inherit-chunks65k-9506cf60",
    "d1024": "cg169-d1024-262k-x16-64-direct65-inherit-chunks65k-82502152",
    "d1536": "cg169-d1536-262k-x16-128-direct65-inherit-chunks65k-dff1d52d",
    "d2048": "cg169-d2048-262k-x16-128-direct65-inherit-chunks65k-gb200-d6eab949",
}
PERIODIC_BATCH = 16
PERIODIC_PILOTS = {
    ("d768", 2): "cg169-d768-262k-x16-64-direct65-inherit-period2-cd5fbb39",
    ("d768", 4): "cg169-d768-262k-x16-64-direct65-inherit-period4-76549b82",
    ("d1024", 2): "cg169-d1024-262k-x16-64-direct65-inherit-period2-849032ac",
    ("d1024", 4): "cg169-d1024-262k-x16-64-direct65-inherit-period4-2fdc1dd2",
    ("d1536", 2): "cg169-d1536-262k-x16-64-direct65-inherit-period2-fb50782e",
    ("d1536", 4): "cg169-d1536-262k-x16-64-direct65-inherit-period4-b3aa69e6",
    ("d2048", 2): "cg169-d2048-262k-x16-64-direct65-inherit-period2-gb200-239da911",
    ("d2048", 4): "cg169-d2048-262k-x16-64-direct65-inherit-period4-gb200-078da812",
}


def split_history(row: GrugLmExample, *, width: int) -> GrugLmExample:
    """Intersect contiguous packed documents with equal-width blocks anchored at row start."""
    segments = row.attn_mask.segment_ids
    if segments is None:
        raise ValueError("Expected packed document IDs in the 262K training row")
    ids = np.asarray(segments[0])
    starts = np.empty_like(ids, dtype=bool)
    starts[0] = False
    starts[1:] = ids[1:] != ids[:-1]
    starts[width::width] = True
    split = np.cumsum(starts, dtype=np.int32)
    split[ids < 0] = -1
    mask = row.attn_mask.with_segment_ids(jax.device_put(split, segments[0].sharding))
    return dataclasses.replace(row, attn_mask=mask)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ChunkData(LmDataConfig):
    history_width: int

    def _train_sets_and_caches(
        self,
        Pos: Axis,
        *,
        initial_batch_size: int | None = None,
        key: PRNGKeyArray,
    ) -> tuple[dict[str, AsyncDataset[GrugLmExample]], dict[str, TreeCache[dict]]]:
        datasets, caches = super()._train_sets_and_caches(Pos, initial_batch_size=initial_batch_size, key=key)
        return {name: ds.map(split_history, width=self.history_width) for name, ds in datasets.items()}, caches


class _PeriodicMixture(MixtureDataset[GrugLmExample]):
    """Restore the ordinary document mask on every kth complete optimizer batch."""

    def __init__(self, base: MixtureDataset[GrugLmExample], *, width: int, period: int):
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
            raise ValueError("Periodic history requires unchanged per-block allocations in a single-stage mixture")
        self.width = width
        self.period = period

    def _history(self, index: int, row: GrugLmExample) -> GrugLmExample:
        update = self._relative_index(index) // PERIODIC_BATCH + 1
        return row if update % self.period == 0 else split_history(row, width=self.width)

    async def get_batch(self, indices: Sequence[int]) -> Sequence[GrugLmExample]:
        # MixtureDataset has reassembled shuffled source groups in request order.
        # One fetch can span steps or contain only a rank's subset of a batch.
        rows = await super().get_batch(indices)
        return [self._history(i, row) for i, row in zip(indices, rows, strict=True)]

    async def getitem_async(self, index: int) -> GrugLmExample:
        return self._history(index, await super().getitem_async(index))


@dataclasses.dataclass(frozen=True, kw_only=True)
class _PeriodicData(LmDataConfig):
    history_width: int
    full_history_period: int

    def train_mixture(
        self, Pos: Axis, batch_schedule: BatchSchedule, *, key: PRNGKeyArray
    ) -> MixtureDataset[GrugLmExample]:
        if self.prior_context_phases or self.mixture_start_step is None:
            raise ValueError("Periodic history requires a fresh mixture at the 65K handoff")
        if any(segment.value != PERIODIC_BATCH for segment in batch_schedule.segments):
            raise ValueError("Periodic history requires 16 rows per optimizer update")
        base = super().train_mixture(Pos, batch_schedule, key=key)
        return _PeriodicMixture(base, width=self.history_width, period=self.full_history_period)


def with_chunk_boundaries(data: LmDataConfig, *, width: int, full_history_period: int | None = None) -> LmDataConfig:
    """Mask training examples after shuffling and epoch slicing, preserving mixture offsets."""
    if not data.block_cross_document_attention:
        raise ValueError("Fixed chunk boundaries require ordinary packed document masking")
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(LmDataConfig)}
    if full_history_period is not None:
        return _PeriodicData(**fields, history_width=width, full_history_period=full_history_period)
    return _ChunkData(**fields, history_width=width)
