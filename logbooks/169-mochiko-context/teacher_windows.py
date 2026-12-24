# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Causal distant passages for paired retrieval teachers on complete packed rows.

The query is the bridge immediately before the first label. Score each
row-aligned passage by distinct four-grams shared with that bridge, favoring
the most recent passage on ties. Draw a different adjacent eligible passage
as a distance control. Separate seeded hashes of the bridge choose the side
and the orientation. Only segment validity inspects the label interval.

Use inside a row-local shard_map. The caller masks shifted supervision at
positions - 1 and drops all slots with zero sign. The packed Grug example
exposes document boundaries but no source identity.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

WINDOWS = 8
BLOCK = 4096
BRIDGE = 2048
LABELS = 2048
GRAM = 4


@dataclass(frozen=True)
class WindowPlan:
    """Token geometry and sampling policy for one packed row."""

    windows: int = WINDOWS
    block: int = BLOCK
    bridge: int = BRIDGE
    labels: int = LABELS
    start: int = 98_304
    stride: int = 20_480
    distance: int = 65_536
    seed: int = 169
    min_matches: int = 1

    def __post_init__(self):
        if not 1 <= self.windows <= 31 or min(self.bridge, self.block) < GRAM:
            raise ValueError("Use up to 31 windows with complete four-grams")
        if self.start < self.bridge or self.distance < self.bridge or not 1 <= self.labels <= self.stride:
            raise ValueError("Need nonoverlapping labels and a complete bridge after the distant passage")
        if self.blocks < 2 or not 1 <= self.min_matches <= min(self.bridge, self.block) - GRAM + 1:
            raise ValueError("Need two distant blocks and an attainable positive match count")

    @property
    def blocks(self) -> int:
        return (self.start + (self.windows - 1) * self.stride - self.distance) // self.block


class TeacherWindows(NamedTuple):
    """First label, passage starts and signed orientation per slot. Zero sign skips the slot."""

    positions: jax.Array
    retrieved: jax.Array
    control: jax.Array
    signs: jax.Array


def _membership(queries: jax.Array, passages: jax.Array, *, distinct: bool) -> jax.Array:
    """Return a bit per matching query for each within-passage four-gram."""
    q_len = queries.shape[1] - GRAM + 1
    p_len = passages.shape[1] - GRAM + 1
    q_count = len(queries) * q_len
    size = q_count + len(passages) * p_len
    keys = tuple(
        jnp.concatenate((queries[:, i : i + q_len].ravel(), passages[:, i : i + p_len].ravel())) for i in range(GRAM)
    )
    # Stable sorting keeps equal words ordered first by query and then by passage.
    # This lets us deduplicate each (word, owner) without a pairwise comparison.
    *words, order = jax.lax.sort((*keys, jnp.arange(size, dtype=jnp.int32)), num_keys=GRAM, is_stable=True)
    changed = jnp.any(jnp.stack([x[1:] != x[:-1] for x in words]), axis=0)
    group = jnp.cumsum(jnp.pad(changed, (1, 0)), dtype=jnp.int32)
    owner = jnp.where(order < q_count, order // q_len, len(queries) + (order - q_count) // p_len)
    first = jnp.pad(changed | (owner[1:] != owner[:-1]), (1, 0), constant_values=True)
    # Each query can add its bit exactly once per group. Other windows therefore
    # cannot affect a query's membership, including windows later in the row.
    bit = jnp.where(first & (order < q_count), 1 << jnp.minimum(owner, 30), 0)
    flags = jnp.zeros(size, jnp.int32).at[group].add(bit, indices_are_sorted=True)[group]
    if distinct:
        flags = jnp.where(first, flags, 0)
    unsorted = jnp.zeros_like(flags).at[order].set(flags, unique_indices=True)
    return unsorted[q_count:].reshape(len(passages), p_len)


def matches(query: jax.Array, retrieved: jax.Array, control: jax.Array) -> jax.Array:
    """Mark labels completing a four-gram in either passage, given three preceding tokens."""
    if retrieved.shape != control.shape or query.shape[:-1] != retrieved.shape[:-1]:
        raise ValueError("Expected aligned teacher queries and passages")
    if min(query.shape[-1], retrieved.shape[-1]) < GRAM:
        raise ValueError("Need complete four-grams")

    def one(q, a, b):
        return _membership(jnp.stack((a, b)), q[None, :], distinct=False)[0] != 0

    flat = (x.reshape(-1, x.shape[-1]) for x in (query, retrieved, control))
    return jax.vmap(one)(*flat).reshape(*query.shape[:-1], query.shape[-1] - GRAM + 1)


def _row(tokens: jax.Array, segments: jax.Array, plan: WindowPlan, salts: jax.Array) -> TeacherWindows:
    position = plan.start + plan.stride * jnp.arange(plan.windows, dtype=jnp.int32)
    starts = plan.block * jnp.arange(plan.blocks, dtype=jnp.int32)
    bridges = tokens[position[:, None] - plan.bridge + jnp.arange(plan.bridge)]
    passages = tokens[: plan.blocks * plan.block].reshape(plan.blocks, plan.block)
    flags = _membership(bridges, passages, distinct=True)
    bits = 1 << jnp.arange(plan.windows, dtype=jnp.int32)
    scores = jnp.sum((flags[None] & bits[:, None, None]) != 0, axis=-1, dtype=jnp.int32)

    # Use contiguous runs because IDs can recur on the far side of padding.
    runs = jnp.cumsum(jnp.pad(segments[1:] != segments[:-1], (1, 0)), dtype=jnp.int32)
    doc = runs[position - 1]
    valid = (segments[position - 1] >= 0) & (runs[position + plan.labels - 1] == doc)
    eligible = (runs[starts][None] == doc[:, None]) & (starts[None] + plan.block <= position[:, None] - plan.distance)
    scores = jnp.where(eligible, scores, -1)
    best = plan.blocks - 1 - jnp.argmax(scores[:, ::-1], axis=1)
    rows = jnp.arange(plan.windows)
    left = (best > 0) & eligible[rows, jnp.maximum(best - 1, 0)]
    right = (best + 1 < plan.blocks) & eligible[rows, jnp.minimum(best + 1, plan.blocks - 1)]
    valid &= (scores[rows, best] >= plan.min_matches) & (left | right)

    # Independent multiply-shift hashes, using only the same visible bridge.
    products = bridges.astype(jnp.uint32)[None] * salts[:, None, :-1]
    codes = jnp.sum(products, axis=-1, dtype=jnp.uint32) + salts[:, -1:]
    choose_left, positive = codes >= jnp.uint32(1 << 31)
    side = jnp.where(left & (~right | choose_left), -1, 1)
    values = (position, best * plan.block, (best + side) * plan.block, jnp.where(positive, 1, -1))
    return TeacherWindows(*(jnp.where(valid, x, 0).astype(jnp.int32) for x in values))


def teacher_windows(tokens: jax.Array, segments: jax.Array, plan: WindowPlan = WindowPlan()) -> TeacherWindows:
    """Choose paired passages on each complete row independently of batch and device order."""
    if tokens.ndim != 2 or segments.shape != tokens.shape:
        raise ValueError("Expected aligned packed token and document rows")
    if plan.start + (plan.windows - 1) * plan.stride + plan.labels > tokens.shape[1]:
        raise ValueError("Every teacher label window must fit in the packed row")
    salts = jax.random.bits(jax.random.key(plan.seed), (2, plan.bridge + 1), dtype=jnp.uint32)
    return jax.vmap(lambda row, ids: _row(row, ids, plan, salts))(tokens, segments)
