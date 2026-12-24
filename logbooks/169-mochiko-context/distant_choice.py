# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train discrimination between distant repeats, with a matched extra-CE control.

At predictor i, a candidate ID last occurred at or before i - guard within
the same contiguous document. Eligibility uses the supervised label x[i+1].
Candidate membership uses the visible prefix only. Both arms keep Grug's
ordinary next-token loss and backpropagate the extra loss through the hidden
state, with a detached output projection.
"""

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from levanter.grug.attention import AttentionMask, fa4_cute_segment_bounds

from experiments.grug.moe_hero_ep.model import _BATCH_AXES, Transformer


class Choice(StrEnum):
    RESTRICTED = "restricted"
    UNRESTRICTED = "unrestricted"


class Sample(NamedTuple):
    positions: jax.Array
    weights: jax.Array
    counts: jax.Array


def sample_predictors(tokens, loss_weight, starts, valid, *, guard: int, predictors: int, seed: int) -> Sample:
    """Sample at most K eligible predictors per row, inverse weighting by their inclusion probability."""
    batch, length = tokens.shape
    rows = jnp.arange(batch)[:, None]
    index = jnp.arange(length, dtype=jnp.int32)
    ids, order = jax.lax.sort_key_val(tokens, jnp.broadcast_to(index, tokens.shape), dimension=1, is_stable=True)
    # Stable sorting makes the preceding equal ID the nearest occurrence, even on packed rows.
    previous = jnp.where(ids[:, 1:] == ids[:, :-1], order[:, :-1], -1)
    prior = jnp.full(tokens.shape, -1, dtype=jnp.int32).at[rows, order[:, 1:]].set(previous)
    eligible = (
        valid[:, :-1]
        & valid[:, 1:]
        & (starts[:, :-1] == starts[:, 1:])
        & (loss_weight[:, :-1] > 0)
        & (prior[:, 1:] >= starts[:, :-1])
        & (prior[:, 1:] <= index[:-1] - guard)
    )

    # The prefix precedes every possible sampled target. Assign priorities by
    # eligible rank so moving the row or shifting its padding doesn't alter the draw.
    key = jax.random.key(seed)
    width = min(guard, 64)
    first = jnp.argmax(valid, axis=1)
    prefix = tokens[rows, jnp.minimum(first[:, None] + jnp.arange(width), length - 1)]
    salt = jax.random.bits(key, shape=(width,), dtype=jnp.uint32)
    codes = jnp.sum(prefix.astype(jnp.uint32) * salt, axis=1, dtype=jnp.uint32)
    priorities = jax.vmap(lambda code: jax.random.permutation(jax.random.fold_in(key, code), length - 1))(codes)
    rank = jnp.cumsum(eligible, axis=1, dtype=jnp.int32) - 1
    scores = jnp.where(eligible, priorities[rows, jnp.maximum(rank, 0)] + 1, 0)
    chosen, positions = jax.lax.top_k(scores, predictors)
    counts = rank[:, -1] + 1
    factor = jnp.maximum(1.0, counts[:, None] / predictors)
    weights = jnp.where(chosen > 0, factor * loss_weight[rows, positions], 0.0)
    return Sample(positions, weights, counts)


def candidate_support(tokens, starts, positions, *, guard: int, vocab_size: int) -> jax.Array:
    """Return a distinct-ID mask per predictor, suppressing IDs with any recent occurrence."""
    index = jnp.arange(tokens.shape[1], dtype=jnp.int32)

    def row(ids, lower, predictors):
        def support(i):
            seen = jnp.where(index <= i, index, -1)
            last = jnp.full((vocab_size,), -1, dtype=jnp.int32).at[ids].max(seen)
            return (last >= lower[i]) & (last <= i - guard)

        return jax.vmap(support)(predictors)

    return jax.vmap(row)(tokens, starts, positions)


def _local_samples(hidden, sample: Sample, cp: int):
    """Give each context shard K/CP samples, exchanging only sampled hidden states."""
    rows = jnp.arange(hidden.shape[0])[:, None]
    if cp == 1:
        return hidden[rows, sample.positions], sample.positions, sample.weights

    shard = jax.lax.axis_index("context")
    length = hidden.shape[1]
    local = sample.positions - shard * length
    owned = (local >= 0) & (local < length)
    states = jnp.where(owned[..., None], hidden[rows, jnp.clip(local, 0, length - 1)], 0)
    states = jax.lax.psum_scatter(states, "context", scatter_dimension=1, tiled=True)
    count = sample.positions.shape[1] // cp
    positions = jax.lax.dynamic_slice_in_dim(sample.positions, shard * count, count, axis=1)
    weights = jax.lax.dynamic_slice_in_dim(sample.weights, shard * count, count, axis=1)
    return states, positions, weights


@dataclass(frozen=True)
class ChoiceObjective:
    """Auxiliary old-token choice loss. The unrestricted arm uses the same labels and weights."""

    mode: Choice
    strength: float = 0.25
    predictors: int = 128
    guard: int = 16384
    seed: int = 169

    def __post_init__(self):
        if not isinstance(self.mode, Choice) or self.guard <= 0 or self.predictors <= 0:
            raise ValueError("Use a Choice arm with positive guard and predictor count")
        if not math.isfinite(self.strength) or self.strength <= 0:
            raise ValueError("Use a finite positive strength")

    def __call__(
        self, model: Transformer, hidden: jax.Array, tokens: jax.Array, loss_weight: jax.Array, mask: AttentionMask
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        mesh = get_abstract_mesh()
        cp = mesh.shape["context"]
        batch, length = tokens.shape
        if mesh.shape["model"] != 1 or self.predictors % cp:
            raise ValueError("Choice requires replicated vocabulary and predictors divisible by context shards")
        if mask.segment_ids is None or not mask.is_causal or length <= max(self.guard + 1, self.predictors):
            raise ValueError("Expected packed, causal rows long enough for a distant repeat")

        row_spec = P(_BATCH_AXES)
        seq_spec = P(_BATCH_AXES, "context" if cp > 1 else None)
        starts, valid = fa4_cute_segment_bounds(
            AttentionMask.causal().with_segment_ids(reshard(mask.segment_ids[0], row_spec)),
            batch_size=batch,
            seq_len=length,
            sliding_window=None,
        )

        def terms(full, ids, weights, lower, active, head):
            sample = sample_predictors(
                ids, weights, lower, active, guard=self.guard, predictors=self.predictors, seed=self.seed
            )
            states, positions, sampled = _local_samples(full, sample, cp)
            targets = ids[jnp.arange(ids.shape[0])[:, None], positions + 1]
            logits = jnp.einsum("bkd,dv->bkv", states, head, preferred_element_type=jnp.float32)
            gold = jnp.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
            if self.mode == Choice.RESTRICTED:
                support = candidate_support(ids, lower, positions, guard=self.guard, vocab_size=head.shape[1])
                # Fill unused samples with finite softmaxes so their zero gradients stay finite.
                logits = jnp.where(support | (sampled == 0)[..., None], logits, -jnp.inf)
            ce = jax.nn.logsumexp(logits, axis=-1) - gold
            return sampled * ce, sampled, sample.counts

        weighted, weights, counts = jax.shard_map(
            terms,
            mesh=mesh,
            in_specs=(seq_spec, row_spec, row_spec, row_spec, row_spec, P()),
            out_specs=(seq_spec, seq_spec, row_spec),
        )(
            hidden,
            reshard(tokens, row_spec),
            reshard(loss_weight, row_spec),
            starts,
            valid,
            reshard(jax.lax.stop_gradient(model.output_proj), P()),
        )
        # Fixed token denominator keeps sparse rows from taking a full batch's gradient budget.
        size = batch * length
        total = jnp.sum(weighted)
        mass = jnp.sum(weights)
        return self.strength * total / size, {
            "row_fraction": jnp.mean(counts > 0),
            "eligible_fraction": jnp.sum(counts) / size,
            "sample_fraction": jnp.sum(weights > 0) / size,
            "choice_ce": total / jnp.where(mass > 0, mass, 1.0),
        }
