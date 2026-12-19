# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Prefill and decode with KV pages on the expert rank that owns each sequence."""

from dataclasses import replace

import haliax as hax
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from levanter.grug.attention._paged_gpu import gpu_paged_attention
from levanter.inference.page_table import PageBatchInfo
from levanter.layers.kv_cache import interleave_kv
from levanter.layers.paged_attention import ragged_paged_attention_append


def _append(pages, keys, values, writes, valid):
    flat = pages.reshape(-1, *pages.shape[2:])
    updates = interleave_kv(keys, values)
    writes = jnp.where(valid, writes, flat.shape[0])
    return flat.at[writes].set(updates, mode="drop", wrap_negative_indices=False).reshape(pages.shape)


def token_local_paged_prefill(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    kv_pages: jax.Array,
    batch: PageBatchInfo,
    *,
    scale: float,
    sliding_window: int | None,
    row_axes: tuple[str, ...],
) -> tuple[jax.Array, jax.Array]:
    """Prefill from compact input rows, writing only to the GPU that owns the sequence."""

    def local(queries, keys, values, pages, local_batch):
        page_ids = local_batch.page_indices.array
        kv_lens = local_batch.seq_lens.array
        offsets = local_batch.cu_q_lens.array
        num_seqs = local_batch.num_seqs
        writes = local_batch.new_token_dests.array
        first_page = jax.lax.axis_index("expert") * pages.shape[0]
        page_count = pages.shape[0]
        page_size = pages.shape[1]
        local_writes = writes - first_page * page_size
        valid = (jnp.arange(writes.size) < offsets[num_seqs]) & (local_writes >= 0)
        valid &= local_writes < page_count * page_size
        pages = _append(pages, keys, values, local_writes, valid)
        rank_indices = page_ids - first_page
        rank_indices = jnp.where((rank_indices >= 0) & (rank_indices < page_count), rank_indices, -1)
        owned = valid.at[offsets[:-1]].get(mode="fill", fill_value=False, wrap_negative_indices=False)
        lengths = jnp.where(owned, kv_lens, 0)
        local_batch = replace(
            local_batch,
            page_indices=hax.named(rank_indices, local_batch.page_indices.axes),
            seq_lens=hax.named(lengths, local_batch.seq_lens.axes),
        )
        result, pages = ragged_paged_attention_append(
            queries,
            pages,
            local_batch,
            sm_scale=scale,
            sliding_window=sliding_window,
            implementation="reference" if jax.default_backend() == "cpu" else "gpu_prefill",
        )
        return jax.lax.psum_scatter(result, "expert", scatter_dimension=0, tiled=True), pages

    rank_pages = P("expert")
    mapped = jax.shard_map(
        local,
        in_specs=(P(), P(), P(), rank_pages, P()),
        out_specs=(P(row_axes), rank_pages),
        check_vma=False,
    )
    return mapped(q, k, v, kv_pages, batch)


def token_local_paged_decode(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    kv_pages: jax.Array,
    page_indices: jax.Array,
    lengths: jax.Array,
    destinations: jax.Array,
    *,
    scale: float,
    sliding_window: int | None,
    max_splits: int = 16,
    row_axes: str | tuple[str, ...] = "expert",
) -> tuple[jax.Array, jax.Array]:
    """Update rank-local KV pages and attend to one position for each live row.

    The expert axis partitions the query rows and the physical KV page pool.
    Page indices and flattened write destinations are global. The caller packs
    rows onto their owning rank. A zero length marks padding, and live rows
    own unique writes.
    """
    if q.ndim != 4 or k.shape != v.shape or k.shape != (q.shape[0], q.shape[1], q.shape[-1]):
        raise ValueError("Expected grouped queries and matching key/value rows")
    if kv_pages.ndim != 4 or kv_pages.shape[2:] != (2 * q.shape[1], q.shape[-1]):
        raise ValueError("Expected interleaved KV pages with matching heads and head dimension")
    if page_indices.shape[0] != q.shape[0] or lengths.shape != (q.shape[0],) or destinations.shape != lengths.shape:
        raise ValueError("Expected a page list, length, and write destination per query row")

    def local_decode(queries, keys, values, pages, indices, upper, writes):
        first_page = jax.lax.axis_index("expert") * pages.shape[0]
        local_indices = indices - first_page
        local_indices = jnp.where((local_indices >= 0) & (local_indices < pages.shape[0]), local_indices, 0)
        local_writes = writes - first_page * pages.shape[1]
        pages = _append(pages, keys, values, local_writes, upper > 0)
        lower = jnp.zeros_like(upper) if sliding_window is None else jnp.maximum(upper - sliding_window, 0)
        bounds = jnp.stack((lower, upper), axis=-1)
        output = gpu_paged_attention(
            queries,
            pages,
            local_indices,
            bounds,
            scale,
            max_splits=max_splits,
            interpret=jax.default_backend() == "cpu",
        )
        return output, pages

    rows = P(row_axes)
    rank_pages = P("expert")
    mapped = jax.shard_map(
        local_decode,
        in_specs=(rows, rows, rows, rank_pages, rows, rows, rows),
        out_specs=(rows, rank_pages),
        check_vma=False,
    )
    return mapped(q, k, v, kv_pages, page_indices, lengths, destinations)
