# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sparse next-token candidates from a frozen transformer, for training and evaluation.

The current predictor i can only use historical keys j < i - GUARD and
their observed successors x[j+1]. Results have shape [batch, query, binding,
candidate, ...], with true and rotated bindings. No label enters retrieval.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard

from .conditional_bias import _biases
from .conditional_report import ARMS, TEMPERATURE
from .continuous_cache import QUERY_BLOCK, _scores_and_states
from .native import BATCH_AXES, NativeScorer
from .residual_bias import _probabilities

GUARD = 16_384 + 512
NEIGHBORS = 8
SUFFIX = 16
RECENT = 4096


class Evidence(NamedTuple):
    features: np.ndarray
    probability: np.ndarray
    hit: np.ndarray


class Policy(NamedTuple):
    """Conditional change in NLL (nats) and normalized candidate masses for each arm."""

    change: np.ndarray
    probability: np.ndarray


def _first(ids, valid):
    same = (ids[..., :, None] == ids[..., None, :]) & valid[..., None, :]
    return valid & ~jnp.tril(same, k=-1).any(axis=-1), same


def _keys(tokens, unit, positions, guard):
    """Combine cosine and exact-suffix retrieval. Count overlapping keys once."""
    rows = jnp.arange(len(tokens))[:, None]
    keys = jnp.arange(tokens.shape[1])
    visible = keys < (positions - guard)[..., None]
    cosine = jnp.einsum("bqd,bsd->bqs", unit[rows, positions], unit, precision=jax.lax.Precision.HIGHEST)
    lengths = jnp.zeros_like(cosine, dtype=jnp.int32)
    for offset in range(SUFFIX):
        shifted = jnp.roll(tokens, offset, axis=1)
        match = shifted[:, None, :] == shifted[rows, positions][..., None]
        lengths += (lengths == offset) & (keys >= offset) & match

    def best(score):
        return jax.lax.top_k(jnp.where(visible, score, -jnp.inf), min(NEIGHBORS, len(keys)))

    # The integer suffix length has strict priority over the cosine tie breaker.
    semantic, exact = best(cosine), best(jnp.where(lengths > 0, 4 * lengths + cosine, -jnp.inf))
    score, index = jax.tree.map(lambda x, y: jnp.concatenate((x, y), axis=-1), semantic, exact)
    valid, _ = _first(index, jnp.isfinite(score))
    similarity = jnp.take_along_axis(cosine, index, axis=-1)
    length = jnp.take_along_axis(lengths, index, axis=-1)
    return index, valid, similarity, length


def candidates(tokens, unit, positions, p, guard):
    """Return unique follower IDs (-1 for padding), masses and causal features."""
    index, valid, similarity, length = _keys(tokens, unit, positions, guard)
    count = jnp.maximum(positions - guard, 1)[..., None]
    rotated = (index + count // 2) % count
    rows = jnp.arange(len(tokens))[:, None, None]
    recent = positions[..., None] - jnp.arange(min(RECENT, tokens.shape[1]))
    recent_ids = jnp.where(recent >= 0, tokens[rows, recent.clip(0)], -1)
    best_cos = jnp.max(jnp.where(valid, similarity, -1), axis=-1, keepdims=True)
    longest = jnp.max(jnp.where(valid, length, 0), axis=-1, keepdims=True)

    def bind(key):
        ids = tokens[rows, jnp.where(valid, key + 1, 0)]
        active, same = _first(ids, valid)
        mass = jnp.take_along_axis(p, ids, axis=-1)
        cosine = jnp.max(jnp.where(same, similarity[..., None, :], -1), axis=-1)
        suffix = jnp.max(jnp.where(same, length[..., None, :], 0), axis=-1)
        age = positions[..., None] - jnp.max(jnp.where(same, index[..., None, :], 0), axis=-1)
        recent_count = (ids[..., None] == recent_ids[..., None, :]).sum(axis=-1)
        features = jnp.stack(
            [
                1 + jnp.log(jnp.maximum(mass, 1e-12)) / 8,
                mass,
                p.max(axis=-1, keepdims=True) - mass,
                4 * cosine - 2,
                4 * (cosine - best_cos),
                jnp.log1p(suffix),
                jnp.log1p(suffix) - jnp.log1p(longest),
                jnp.log1p(same.sum(axis=-1)),
                jnp.log1p(recent_count),
                age / 65_536,
            ],
            axis=-1,
        )
        return jnp.where(active, ids, -1), jnp.where(active, mass, 0), jnp.where(active[..., None], features, 0)

    return jax.tree.map(lambda x, y: jnp.stack((x, y), axis=2), bind(index), bind(rotated))


def _conditional(hidden, tokens, positions, labels, head, ids, base_mass):
    """Preserve the base prompt bank and evaluate the same bonus under each corrected distribution."""
    global_bias, local_bias = _biases(hidden, tokens, positions, head, positions[:, 0], TEMPERATURE)
    p = _probabilities(hidden[jnp.arange(len(hidden))[:, None], positions], head)
    active = (positions[:, :1] > 0) & (positions >= positions[:, :1])

    def arm(coefficients):
        bias = coefficients[0] * global_bias + coefficients[1] * local_bias
        scaled = p * jnp.exp(bias)
        normalizer = scaled.sum(axis=-1)
        label_bias = jnp.take_along_axis(bias, labels[..., None], axis=-1)[..., 0]
        mass = jnp.take_along_axis(scaled[..., None, :], ids.clip(0), axis=-1)
        masses = jnp.where(ids >= 0, mass / normalizer[..., None, None], 0)
        return jnp.where(active, jnp.log(normalizer) - label_bias, 0), jnp.where(
            active[..., None, None], masses, base_mass
        )

    delta, probability = jax.lax.map(arm, jnp.asarray(tuple(ARMS.values()), dtype=jnp.float32))
    return Policy(jnp.moveaxis(delta, 0, 2), jnp.moveaxis(probability, 0, 2))


def _extract_shard(hidden, tokens, positions, labels, head, *, guard, policy):
    batch, count = positions.shape
    width = min(QUERY_BLOCK, count)
    states = hidden.astype(jnp.float32)
    norm = jnp.sum(states * states, axis=-1, keepdims=True)
    unit = states * jax.lax.rsqrt(jnp.where(norm > 0, norm, 1))

    def block(indices):
        p = _probabilities(hidden[jnp.arange(batch)[:, None], indices], head)
        return candidates(tokens, unit, indices, p, guard)

    padded = jnp.pad(positions, ((0, 0), (0, -count % width)))
    tiles = jax.lax.map(block, padded.reshape(batch, -1, width).swapaxes(0, 1))
    ids, mass, features = (x.swapaxes(0, 1).reshape(batch, -1, *x.shape[3:])[:, :count] for x in tiles)
    evidence = Evidence(features, mass, ids == labels[..., None, None])
    correction = _conditional(hidden, tokens, positions, labels, head, ids, mass) if policy else None
    return evidence, correction


@partial(jax.jit, static_argnames=("guard", "policy"))
def _extract(hidden, tokens, positions, labels, head, *, guard, policy):
    result = jax.shard_map(
        partial(_extract_shard, guard=guard, policy=policy),
        mesh=get_abstract_mesh(),
        in_specs=(P(BATCH_AXES),) * 4 + (P(),),
        out_specs=P(BATCH_AXES),
    )(hidden, tokens, positions, labels, reshard(head, P()))
    return jax.tree.map(lambda x: reshard(x, P()), result)


def extract(
    scorer: NativeScorer,
    tokens: np.ndarray,
    positions: np.ndarray,
    targets: np.ndarray,
    *,
    guard: int = GUARD,
    policy: bool = False,
) -> tuple[np.ndarray, Evidence, Policy | None]:
    """Run one native forward. For policy scoring the first query starts the fixed prompt bank."""
    if guard < 0 or (policy and ((positions != 0) & (positions < positions[:, :1])).any()):
        raise ValueError("Require a nonnegative guard and the first predictor before any later query")
    with jax.set_mesh(scorer.mesh):
        ids, indices, labels = scorer._inputs(tokens, positions, targets)
        native, hidden = _scores_and_states(scorer.scoring_model, ids, indices, labels)
        result = _extract(hidden, ids, indices, labels, scorer.model.output_proj, guard=guard, policy=policy)
        return np.asarray(native), *jax.tree.map(np.asarray, result)
