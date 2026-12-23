# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Causal continuous cache for teacher-forced Mochiko scoring (Grave et al., 2016).

Each normalized final hidden state h[j] is a key for its observed successor
x[j+1]. A predictor at i can retrieve entries with j < i - guard. A cache miss
has probability zero. An empty cache has NaN probability and should receive
zero interpolation weight.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, get_abstract_mesh, reshard
from jax.sharding import PartitionSpec as P

from .native import BATCH_AXES, NativeScorer, _project

QUERY_BLOCK = 32


def _cache_shard(hidden, tokens, positions, targets, temperatures, guards):
    """Compute cache masses locally, keeping one [batch, query block, sequence] score tile."""
    batch, count = positions.shape
    width = min(QUERY_BLOCK, count)

    def blocks(array):
        padded = jnp.pad(array, ((0, 0), (0, -count % width)))
        return padded.reshape(batch, -1, width).swapaxes(0, 1)

    states = hidden.astype(jnp.float32)
    norm_sq = jnp.sum(states * states, axis=-1, keepdims=True)
    unit = states * jax.lax.rsqrt(jnp.where(norm_sq > 0, norm_sq, 1.0))
    rows = jnp.arange(batch)[:, None]
    keys = jnp.arange(tokens.shape[1])
    # The dummy final successor is always outside the strict visibility mask.
    successors = jnp.pad(tokens[:, 1:], ((0, 0), (0, 1)))

    def query_block(block):
        indices, labels = block
        cosine = jnp.einsum("bqd,bsd->bqs", unit[rows, indices], unit, precision=jax.lax.Precision.HIGHEST)
        hit = successors[:, None, :] == labels[..., None]

        def by_guard(guard):
            visible = keys < (indices - guard)[..., None]

            def by_temperature(temperature):
                logits = jnp.where(visible, cosine * temperature, -jnp.inf)
                peak = jnp.max(logits, axis=-1)
                weights = jnp.exp(logits - jnp.where(indices > guard, peak, 0.0)[..., None])
                # Partition before summing. Independently reducing the denominator can
                # round it below the numerator for a nearly deterministic distribution.
                matched = jnp.sum(jnp.where(hit, weights, 0.0), axis=-1)
                missed = jnp.sum(jnp.where(hit, 0.0, weights), axis=-1)
                return jnp.stack((matched, missed), axis=-1)

            return jax.lax.map(by_temperature, temperatures)

        return jax.lax.map(by_guard, guards).transpose(2, 3, 0, 1, 4)

    mass = jax.lax.map(query_block, (blocks(positions.astype(jnp.int32)), blocks(targets)))
    return mass.swapaxes(0, 1).reshape(batch, -1, guards.size, temperatures.size, 2)[:, :count]


def _probabilities(partitions: np.ndarray) -> np.ndarray:
    """Normalize the two small reductions on the host, avoiding approximate GPU reciprocals."""
    pairs = np.asarray(partitions, dtype=np.float64)
    if not np.isfinite(pairs).all() or (pairs < 0).any():
        raise ValueError("Invalid cache partition sums")
    total = pairs.sum(axis=-1)
    return pairs[..., 0] / np.where(total > 0, total, np.nan)


@eqx.filter_jit
def _scores_and_states(model, tokens, positions, targets):
    hidden, _ = model(tokens)
    rows = jnp.arange(tokens.shape[0])[:, None]
    selected = hidden.at[rows, positions].get(out_sharding=P(BATCH_AXES, None, None))
    return _project(selected, model.output_proj, targets), hidden


@jax.jit
def _cache_batch(hidden, tokens, positions, targets, temperatures, guards):
    # Keep the native BF16 output boundary before the FP32 normalization.
    mass = jax.shard_map(
        _cache_shard,
        mesh=get_abstract_mesh(),
        in_specs=(P(BATCH_AXES),) * 4 + (P(), P()),
        out_specs=P(BATCH_AXES),
    )(hidden, tokens, positions, targets, temperatures, guards)
    return reshard(mass, P())


def cache_scores(
    scorer: NativeScorer,
    tokens: np.ndarray,
    positions: np.ndarray,
    targets: np.ndarray,
    temperatures: tuple[float, ...],
    guards: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Return native log probabilities [B,T] and cache masses [B,T,guard,temperature].

    Supply the same host arrays as NativeScorer.score, one right-padded document
    per row. Temperature multiplies cosine similarity. Guard zero includes x[i].
    Position zero has no visible memory, including padded predictions at zero.
    """
    scales = np.asarray(temperatures, dtype=np.float32)
    if not scales.size or not np.isfinite(scales).all():
        raise ValueError("Provide one or more finite cache temperatures")
    if not guards or any(not isinstance(g, (int, np.integer)) or g < 0 for g in guards):
        raise ValueError("Cache guards must be nonnegative integers")
    with jax.set_mesh(scorer.mesh):
        replicated = NamedSharding(scorer.mesh, P())
        ids, indices, labels = scorer._inputs(tokens, positions, targets)
        # A guard extending beyond the row always leaves an empty cache. Cap
        # before converting to signed int32 so a large guard cannot wrap.
        distances = np.asarray([min(g, tokens.shape[1]) for g in guards], dtype=np.int32)
        logps, hidden = _scores_and_states(scorer.scoring_model, ids, indices, labels)
        masses = _cache_batch(
            hidden,
            ids,
            indices,
            labels,
            jax.device_put(scales, replicated),
            jax.device_put(distances, replicated),
        )
        return np.asarray(logps), _probabilities(np.asarray(masses))
