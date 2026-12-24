# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sparse, shiftable attention targets for unique distant four-token cues.

Predictor i is eligible using the visible prefix and the next position's
supervision and segment metadata. Its label value never enters the test.
Row-wide top-k sampling can depend on which later predictors are eligible.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .teacher_windows import GRAM

_REGION = 16_384
_MARGIN = 8


class CueBatch(NamedTuple):
    """Predictors [B,K], keys [B,K,1+N], original weights [B,K] and pre-sampling counts [B]."""

    positions: jax.Array
    keys: jax.Array
    weights: jax.Array
    eligible: jax.Array


def _previous(tokens: jax.Array) -> jax.Array:
    """Index the last exact four-gram ending strictly before each predictor."""
    length = tokens.shape[0]
    size = length - GRAM + 1
    grams = tuple(tokens[offset : offset + size] for offset in range(GRAM))
    index = jnp.arange(GRAM - 1, length, dtype=jnp.int32)
    # Equal tuples retain chronological order, even across packed documents.
    *words, order = jax.lax.sort((*grams, index), num_keys=GRAM, is_stable=True)
    same = jnp.all(jnp.stack([word[1:] == word[:-1] for word in words]), axis=0)
    previous = jnp.pad(jnp.where(same, order[:-1], -1), (1, 0), constant_values=-1)
    return jnp.full(length, -1, dtype=jnp.int32).at[order].set(previous, unique_indices=True)


def _pool(start: jax.Array, stop: jax.Array, j: jax.Array):
    """Return two legal intervals compressed to a contiguous rank space."""
    # A base key k must have k+1 <= stop. Center on j+1 and retain the
    # full region when clipped by the document or distance limit.
    lo = jnp.maximum(start, jnp.minimum(j + 1 - _REGION // 2, stop - _REGION))
    hi = jnp.maximum(lo, jnp.minimum(stop, lo + _REGION))
    # Neither k nor k+1 may come within eight slots of [j-3, j+2].
    left = jnp.clip(j - GRAM - _MARGIN, lo, hi)
    right = jnp.clip(j + 3 + _MARGIN, lo, hi)
    return lo, left, right, (left - lo) + (hi - right)


def sample_cues(
    tokens: jax.Array,
    weights: jax.Array,
    lower: jax.Array,
    valid: jax.Array,
    *,
    count: int = 128,
    guard: int = 65_536,
    negatives: int = 31,
    seed: int = 169,
) -> CueBatch:
    """Sample complete local rows [B,L] with replicated context and causal document bounds.

    Key zero points just past the only earlier occurrence. Every key may be
    shifted by one for the control. Zero-weight padding has zero indices.
    Sampling priorities and stratified negative draws depend on position and
    seed, so the same predictor retains its keys across different subsamples.
    """
    if tokens.ndim != 2 or not (tokens.shape == weights.shape == lower.shape == valid.shape):
        raise ValueError("Expected aligned packed [batch, length] rows")
    length = tokens.shape[1]
    if length < GRAM or min(count, guard, negatives) < 1 or negatives >= _REGION:
        raise ValueError("Expected complete cues and positive sample size, distance and negative count")
    sample_key, pool_key = jax.random.split(jax.random.key(seed))
    index = jnp.arange(length, dtype=jnp.int32)
    priority = jax.random.bits(sample_key, (length,), dtype=jnp.uint32) | 1

    def row(ids, weight, start, active):
        prior = _previous(ids)
        # An invalid gap also ends a run when document IDs recur after padding.
        start = jax.lax.cummax(jnp.where(active, start, index + 1), axis=0)
        supervised = active[:-1] & active[1:] & (start[:-1] == start[1:])
        first = start + GRAM - 1
        _, _, _, available = _pool(start, index - guard, prior)
        eligible = (
            jnp.pad(supervised, (0, 1))
            & (weight > 0)
            & (prior >= first)
            & (prior[jnp.maximum(prior, 0)] < first)
            & (prior + 2 <= index - guard)
            & (available >= negatives)
        )

        score, pos = jax.lax.top_k(jnp.where(eligible, priority, 0), min(count, length))
        score, pos = (jnp.pad(x, (0, count - len(x))) for x in (score, pos))
        j = prior[pos]
        lo, left, right, size = _pool(start[pos], pos - guard, j)
        # One draw per nonempty rank stratum gives distinct slots. Generate
        # random offsets only for the selected predictors, never [L,N].
        edges = size[:, None] * jnp.arange(negatives + 1, dtype=jnp.int32) // negatives
        width = jnp.maximum(1, jnp.diff(edges, axis=1))
        bits = jax.vmap(lambda i: jax.random.bits(jax.random.fold_in(pool_key, i), (negatives,), dtype=jnp.uint32))(pos)
        ranks = edges[:, :-1] + (bits % width.astype(jnp.uint32)).astype(jnp.int32)
        slots = lo[:, None] + ranks
        slots += jnp.where(slots >= left[:, None], (right - left)[:, None], 0)
        keys = jnp.concatenate(((j + 1)[:, None], slots), axis=1)
        keep = score > 0
        return CueBatch(
            jnp.where(keep, pos, 0),
            jnp.where(keep[:, None], keys, 0),
            jnp.where(keep, weight[pos], 0),
            jnp.sum(eligible, dtype=jnp.int32),
        )

    return jax.vmap(row)(tokens, weights, lower, valid)
