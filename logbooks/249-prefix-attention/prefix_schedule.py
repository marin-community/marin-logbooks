# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Equal-sized Q/K tiles over packed, unpadded documents in sequence order."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from levanter.grug.attention._fa4_cute_backend import _block_sparse_indices


class Layout(NamedTuple):
    """Per-token arrays [batch, sequence]. Document and segment runs are contiguous."""

    document: jax.Array
    segment: jax.Array
    control: jax.Array


class TileLists(NamedTuple):
    partial_count: jax.Array
    partial_index: jax.Array
    full_count: jax.Array
    full_index: jax.Array


def classify(layout: Layout, tile: int) -> tuple[jax.Array, jax.Array]:
    """Return partial and full masks [batch, Q blocks, K blocks] without a token-pair mask."""
    doc, seg, ctrl = layout
    batch, length = doc.shape
    if length % tile:
        raise ValueError("Sequence length must be divisible by tile size")
    # Monotone run numbers permit local segment IDs to restart for each document.
    new_doc = doc[:, 1:] != doc[:, :-1]
    new_seg = new_doc | (seg[:, 1:] != seg[:, :-1])
    run = jnp.pad(jnp.cumsum(new_seg, axis=1, dtype=jnp.int32), ((0, 0), (1, 0)))
    runs = run.reshape(batch, -1, tile)
    controls = ctrl.reshape(batch, -1, tile)
    documents = doc.reshape(batch, -1, tile)
    block = jnp.arange(length // tile)
    before = block[:, None] > block[None, :]
    diagonal = block[:, None] == block[None, :]

    # For disjoint blocks, a common control run can only cross the adjacent-facing ends.
    first_control = jnp.min(jnp.where(controls, runs, length), axis=2)
    last_control = jnp.max(jnp.where(controls, runs, -1), axis=2)
    first_run = runs[:, :, 0, None]
    last_run = runs[:, :, -1, None]
    some_control = (first_run <= last_control[:, None, :]) & (last_run >= first_control[:, None, :])
    all_control = (first_run == last_control[:, None, :]) & (last_run == first_control[:, None, :])

    # Earlier key blocks share text iff their last text and the query block's first text share a document.
    first_text = jnp.argmax(~controls, axis=2, keepdims=True)
    last_text = tile - 1 - jnp.argmax(~controls[:, :, ::-1], axis=2, keepdims=True)
    first_doc = jnp.take_along_axis(documents, first_text, axis=2)
    last_doc = jnp.take_along_axis(documents, last_text, axis=2).swapaxes(1, 2)
    has_text = jnp.any(~controls, axis=2)
    some_text = before & has_text[:, :, None] & has_text[:, None, :] & (first_doc == last_doc)
    all_text = before & ~jnp.any(controls, axis=2)[:, :, None] & (documents[:, :, -1, None] == last_doc)

    # A mixed key block must pass both universal tests, using the first and last text document.
    all_text &= documents[:, :, 0, None] == first_doc.swapaxes(1, 2)
    if tile == 1:
        all_text |= diagonal & has_text[:, :, None]
    full = (all_control | ~jnp.any(controls, axis=2)[:, None, :]) & (all_text | ~has_text[:, None, :])
    return (diagonal | some_control | some_text) & ~full, full


def compact(partial: jax.Array, full: jax.Array) -> TileLists:
    """Use Grug's FA4 packing convention, shared by all heads."""
    blocks = _block_sparse_indices(partial, full)
    return TileLists(blocks.partial_block_cnt, blocks.partial_block_idx, blocks.full_block_cnt, blocks.full_block_idx)
