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
CUT_PERIODS = tuple(range(4, 11))
HALF_HISTORY_WIDTH = 131_072
TERMINAL_CUT_SAVES = (8, 16, 32, 64, 128, 256, 512, 1024, 1833)
# Keys are (full-history period, cut-history period). Each flag applies to a
# complete optimizer batch, starting at the first draw of the direct 262K leg.
CUT_PATTERNS: dict[tuple[int | None, int | None], tuple[bool, ...]] = {
    (2, None): (True, False),
    (4, None): (True, True, True, False),
    **{(None, k): (True,) + (False,) * (k - 1) for k in CUT_PERIODS},
}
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
CUT_PERIODIC_PILOTS = {
    ("d768", 4): "cg169-d768-262k-x16-64-direct65-inherit-cutperiod4-de8808dc",
    ("d1024", 4): "cg169-d1024-262k-x16-64-direct65-inherit-cutperiod4-74638e3e",
    ("d1536", 4): "cg169-d1536-262k-x16-64-direct65-inherit-cutperiod4-326eb7f2",
    ("d2048", 4): "cg169-d2048-262k-x16-64-direct65-inherit-cutperiod4-gb200-b1745edc",
}
LONG_CUT_PILOTS = {
    "d768": "cg169-d768-262k-x16-95-direct65-inherit-cutperiod4-f54bf588",
    "d1024": "cg169-d1024-262k-x16-254-direct65-inherit-cutperiod4-86833f0c",
    "d1536": "cg169-d1536-262k-x16-754-direct65-inherit-cutperiod4-2c55fe21",
    "d2048": "cg169-d2048-262k-x16-256-direct65-inherit-cutperiod4-gb200-709d34b3",
}
HALF_CUT_PILOTS = {
    "d768": "cg169-d768-262k-x16-95-direct65-inherit-cutperiod4-w131072-4111c99d",
    "d1024": "cg169-d1024-262k-x16-254-direct65-inherit-cutperiod4-w131072-c460b284",
    "d1536": "cg169-d1536-262k-x16-754-direct65-inherit-cutperiod4-w131072-9d65ab81",
    "d2048": "cg169-d2048-262k-x16-256-direct65-inherit-cutperiod4-w131072-gb200-4150e311",
}
# The 1833-update d2048 runs restart at the direct parent, including the first
# 256 updates. Period 4 uses 131072-token blocks. Periods 5 through 10 use 65536.
TERMINAL_CUT_PILOTS = {
    4: "cg169-d2048-262k-x16-1833-direct65-inherit-cutperiod4-w131072-gb200-ecb00e37",
    5: "cg169-d2048-262k-x16-1833-direct65-inherit-cutperiod5-gb200-04ebce77",
    6: "cg169-d2048-262k-x16-1833-direct65-inherit-cutperiod6-gb200-7e78b1e3",
    7: "cg169-d2048-262k-x16-1833-direct65-inherit-cutperiod7-gb200-a2c4cba4",
    8: "cg169-d2048-262k-x16-1833-direct65-inherit-cutperiod8-gb200-906146f2",
    9: "cg169-d2048-262k-x16-1833-direct65-inherit-cutperiod9-gb200-7d97aaf5",
    10: "cg169-d2048-262k-x16-1833-direct65-inherit-cutperiod10-gb200-10a195f4",
}
ADAPTIVE_PILOTS = {
    ("d768", 5): "cg169-d768-262k-x16-95-direct65-inherit-cutperiod5-64b3bd90",
    ("d768", 6): "cg169-d768-262k-x16-95-direct65-inherit-cutperiod6-f509430e",
    ("d768", 7): "cg169-d768-262k-x16-95-direct65-inherit-cutperiod7-583ffd91",
    ("d768", 8): "cg169-d768-262k-x16-95-direct65-inherit-cutperiod8-4f3bdbd1",
    ("d768", 9): "cg169-d768-262k-x16-95-direct65-inherit-cutperiod9-4d3b8ca7",
    ("d768", 10): "cg169-d768-262k-x16-95-direct65-inherit-cutperiod10-090c17d5",
    ("d1024", 5): "cg169-d1024-262k-x16-254-direct65-inherit-cutperiod5-d646064b",
    ("d1024", 6): "cg169-d1024-262k-x16-254-direct65-inherit-cutperiod6-d1a4fbe1",
    ("d1024", 7): "cg169-d1024-262k-x16-254-direct65-inherit-cutperiod7-0b840f96",
    ("d1024", 8): "cg169-d1024-262k-x16-254-direct65-inherit-cutperiod8-bfd8194e",
    ("d1024", 9): "cg169-d1024-262k-x16-254-direct65-inherit-cutperiod9-0533588e",
    ("d1024", 10): "cg169-d1024-262k-x16-254-direct65-inherit-cutperiod10-96377465",
    ("d1536", 5): "cg169-d1536-262k-x16-754-direct65-inherit-cutperiod5-e9f62d34",
    ("d1536", 6): "cg169-d1536-262k-x16-754-direct65-inherit-cutperiod6-b6901f9b",
    ("d1536", 7): "cg169-d1536-262k-x16-754-direct65-inherit-cutperiod7-f2687483",
    ("d1536", 8): "cg169-d1536-262k-x16-754-direct65-inherit-cutperiod8-8e70f164",
    ("d1536", 9): "cg169-d1536-262k-x16-754-direct65-inherit-cutperiod9-87dbfee9",
    ("d1536", 10): "cg169-d1536-262k-x16-754-direct65-inherit-cutperiod10-a7b3a1f7",
    ("d2048", 5): "cg169-d2048-262k-x16-256-direct65-inherit-cutperiod5-gb200-5176e0e1",
    ("d2048", 6): "cg169-d2048-262k-x16-256-direct65-inherit-cutperiod6-gb200-8a3f16e9",
    ("d2048", 7): "cg169-d2048-262k-x16-256-direct65-inherit-cutperiod7-gb200-f2f0577b",
    ("d2048", 8): "cg169-d2048-262k-x16-256-direct65-inherit-cutperiod8-gb200-768b292d",
    ("d2048", 9): "cg169-d2048-262k-x16-256-direct65-inherit-cutperiod9-gb200-655932f7",
    ("d2048", 10): "cg169-d2048-262k-x16-256-direct65-inherit-cutperiod10-gb200-61729f69",
}


def long_cut_saves(size: str) -> tuple[int, ...]:
    """Return all offsets in the standalone periodic-cut run from the direct 65K parent."""
    from .direct_262 import LONG_TARGETS, SAVES  # noqa: PLC0415 - direct_262 imports train and hence this module.

    if size not in LONG_CUT_PILOTS:
        raise ValueError("Expected a registered periodic-cut width")
    return (*SAVES[size], LONG_TARGETS[0]) if size == "d2048" else SAVES[size]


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
    """Choose full or reduced history by optimizer batch relative to the data handoff."""

    def __init__(self, base: MixtureDataset[GrugLmExample], *, width: int, cuts: tuple[bool, ...]):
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
        self.cuts = cuts

    def _history(self, index: int, row: GrugLmExample) -> GrugLmExample:
        batch = self._relative_index(index) // PERIODIC_BATCH
        return split_history(row, width=self.width) if self.cuts[batch % len(self.cuts)] else row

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
    full_history_period: int | None
    cut_history_period: int | None = dataclasses.field(default=None, metadata={"fingerprint_omit_value": None})

    def train_mixture(
        self, Pos: Axis, batch_schedule: BatchSchedule, *, key: PRNGKeyArray
    ) -> MixtureDataset[GrugLmExample]:
        if self.prior_context_phases or self.mixture_start_step is None:
            raise ValueError("Periodic history requires a fresh mixture at the 65K handoff")
        if any(segment.value != PERIODIC_BATCH for segment in batch_schedule.segments):
            raise ValueError("Periodic history requires 16 rows per optimizer update")
        base = super().train_mixture(Pos, batch_schedule, key=key)
        cuts = CUT_PATTERNS[self.full_history_period, self.cut_history_period]
        return _PeriodicMixture(base, width=self.history_width, cuts=cuts)


def with_chunk_boundaries(
    data: LmDataConfig,
    *,
    width: int,
    full_history_period: int | None = None,
    cut_history_period: int | None = None,
) -> LmDataConfig:
    """Mask training examples after shuffling and epoch slicing, preserving mixture offsets."""
    if not data.block_cross_document_attention:
        raise ValueError("Fixed chunk boundaries require ordinary packed document masking")
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(LmDataConfig)}
    if full_history_period is not None or cut_history_period is not None:
        if (full_history_period, cut_history_period) not in CUT_PATTERNS:
            raise ValueError("Choose one registered full-history or cut-history period")
        return _PeriodicData(
            **fields, history_width=width, full_history_period=full_history_period, cut_history_period=cut_history_period
        )
    return _ChunkData(**fields, history_width=width)
