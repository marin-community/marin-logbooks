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

import jax
import numpy as np
from haliax import Axis
from jaxtyping import PRNGKeyArray
from levanter.data.dataset import AsyncDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.store.cache import TreeCache

CUT_PILOTS = {
    "d768": "cg169-d768-262k-x16-64-direct65-inherit-chunks65k-9506cf60",
    "d1024": "cg169-d1024-262k-x16-64-direct65-inherit-chunks65k-82502152",
    "d1536": "cg169-d1536-262k-x16-128-direct65-inherit-chunks65k-dff1d52d",
    "d2048": "cg169-d2048-262k-x16-128-direct65-inherit-chunks65k-gb200-d6eab949",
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


def with_chunk_boundaries(data: LmDataConfig, *, width: int) -> LmDataConfig:
    """Mask training examples after shuffling and epoch slicing, preserving mixture offsets."""
    if not data.block_cross_document_attention:
        raise ValueError("Fixed chunk boundaries require ordinary packed document masking")
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(LmDataConfig)}
    return _ChunkData(**fields, history_width=width)
