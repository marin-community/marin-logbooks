# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Learn a causal probability mixture over native Mochiko and two within-document caches.

A key j predicts its observed successor x[j+1]. Only j < i - guard may vote
at predictor i. The semantic cache aggregates the 64 nearest states and the
lexical cache aggregates all followers tied for longest matching suffix.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard

from .bonus_features import GUARD, RECENT, SUFFIX
from .bonus_model import BATCH, EPOCHS, HIDDEN, RATE, SEED
from .conditional_bias import _changes
from .conditional_report import TEMPERATURE
from .continuous_cache import QUERY_BLOCK, _scores_and_states
from .continuous_cache import _probabilities as cache_mass
from .native import BATCH_AXES, NativeScorer
from .residual_bias import _probabilities

NEIGHBORS = 64
COSINE = 32.0
MIN_SUFFIX = 2
MAX_WEIGHT = 0.5
VARIANTS = ("native", "joint", "constant", "semantic", "lexical", "rotated")
BINDING = (0, 0, 0, 0, 1)
ALLOWED = ((1, 1), (1, 1), (1, 0), (0, 1), (1, 1))


class Batch(NamedTuple):
    """Host-side predictions, causal features, cache availability and observed-label masses."""

    native: np.ndarray
    features: np.ndarray
    active: np.ndarray
    mass: np.ndarray


def _votes(tokens, unit, positions, guard):
    rows = jnp.arange(len(tokens))[:, None]
    keys = jnp.arange(tokens.shape[1])
    visible = keys < (positions - guard)[..., None]
    similarity = jnp.einsum("bqd,bsd->bqs", unit[rows, positions], unit, precision=jax.lax.Precision.HIGHEST)
    top, index = jax.lax.top_k(jnp.where(visible, similarity, -jnp.inf), min(NEIGHBORS, len(keys)))
    valid = jnp.isfinite(top)
    best = jnp.where(valid[..., 0], top[..., 0], 0)
    gaps = jnp.where(valid, COSINE * (best[..., None] - top), 0)
    semantic = jnp.where(valid, jnp.exp(-gaps), 0)
    effective = semantic.sum(axis=-1) ** 2 / jnp.maximum(jnp.square(semantic).sum(axis=-1), 1)

    lengths = jnp.zeros_like(similarity, dtype=jnp.int32)
    for offset in range(SUFFIX):
        shifted = jnp.roll(tokens, offset, axis=1)
        match = shifted[:, None, :] == shifted[rows, positions][..., None]
        lengths += (lengths == offset) & (keys >= offset) & match
    longest = jnp.where(visible, lengths, 0).max(axis=-1)
    recent = (keys < positions[..., None]) & (keys >= positions[..., None] - RECENT)
    local = jnp.where(recent, lengths, 0).max(axis=-1)
    lexical = visible & (longest[..., None] >= MIN_SUFFIX) & (lengths == longest[..., None])

    semantic_features = [4 * best - 2, gaps[..., :2].max(axis=-1), gaps.max(axis=-1), jnp.log1p(effective)]
    lexical_features = [jnp.log1p(longest), jnp.log1p(local), jnp.log1p(lexical.sum(axis=-1)) / 4]
    return index, semantic, lexical.astype(jnp.float32), semantic_features, lexical_features


def _distribution(ids, votes, log_p):
    """Aggregate repeated successors before computing confidence or comparing with the native model."""
    vocab = log_p.shape[-1]

    def histogram(indices, weights):
        valid = jnp.where(weights > 0, indices, vocab)
        return jnp.zeros(vocab, jnp.float32).at[valid].add(weights, mode="drop")

    counts = jax.vmap(jax.vmap(histogram))(ids, votes)
    q = counts / jnp.maximum(votes.sum(axis=-1, keepdims=True), 1)
    mode = jnp.argmax(q, axis=-1, keepdims=True)
    native = jnp.where(votes.any(axis=-1), jnp.take_along_axis(log_p, mode, axis=-1)[..., 0], 0)
    entropy = jax.scipy.special.entr(q).sum(axis=-1)
    kl = -(q * log_p).sum(axis=-1) - entropy
    return q, [q.max(axis=-1), native / 4, entropy / 4, kl / 4]


def _tile(tokens, unit, positions, p, labels, guard):
    index, semantic, lexical, sem_features, lex_features = _votes(tokens, unit, positions, guard)
    active = jnp.stack((semantic.any(axis=-1), lexical.any(axis=-1)), axis=-1)
    count = jnp.maximum(positions - guard, 0)[..., None]
    keys = jnp.arange(tokens.shape[1])
    rows = jnp.arange(len(tokens))[:, None, None]
    log_p = jnp.log(p.clip(1e-20))
    common = [p.max(axis=-1), -(p * log_p).sum(axis=-1) / 4]

    def binding(bound):
        followers = tokens[rows, jnp.where(keys < count, bound + 1, 0)]
        selected = jnp.take_along_axis(followers, index, axis=-1)
        s, sf = _distribution(selected, semantic, log_p)
        l, lf = _distribution(followers, lexical, log_p)
        agreement = jnp.minimum(s, l).sum(axis=-1)
        features = jnp.stack([*common, *sem_features, *sf, *lex_features, *lf, agreement], axis=-1)

        # Labels enter only these two likelihood reductions, never the gate features.
        def partition(ids, votes):
            hit = ids == labels[..., None]
            return jnp.stack(((hit * votes).sum(axis=-1), (~hit * votes).sum(axis=-1)), axis=-1)

        return features, jnp.stack((partition(selected, semantic), partition(followers, lexical)), axis=-2)

    rotated = (keys + count // 2) % jnp.maximum(count, 1)
    features, partitions = jax.tree.map(lambda a, b: jnp.stack((a, b), axis=2), binding(keys), binding(rotated))
    return features, active, partitions


def _shard(hidden, tokens, positions, labels, head, *, guard):
    batch, count = positions.shape
    width = min(QUERY_BLOCK, count)
    states = hidden.astype(jnp.float32)
    norm = jnp.sum(states * states, axis=-1, keepdims=True)
    unit = states * jax.lax.rsqrt(jnp.where(norm > 0, norm, 1))

    def tiles(x):
        return jnp.pad(x, ((0, 0), (0, -count % width))).reshape(batch, -1, width).swapaxes(0, 1)

    def block(inputs):
        index, target = inputs
        p = _probabilities(hidden[jnp.arange(batch)[:, None], index], head)
        return _tile(tokens, unit, index, p, target, guard)

    result = jax.lax.map(block, (tiles(positions), tiles(labels)))
    return tuple(x.swapaxes(0, 1).reshape(batch, -1, *x.shape[3:])[:, :count] for x in result)


@partial(jax.jit, static_argnames=("guard",))
def _extract(hidden, tokens, positions, labels, head, *, guard):
    result = jax.shard_map(
        partial(_shard, guard=guard),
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
) -> tuple[Batch, np.ndarray | None]:
    """Run one frozen forward and normalize cache masses in FP64, including misses."""
    if guard < 0 or (policy and ((positions != 0) & (positions < positions[:, :1])).any()):
        raise ValueError("Require a nonnegative guard and the first query before the other policy queries")
    with jax.set_mesh(scorer.mesh):
        ids, indices, labels = scorer._inputs(tokens, positions, targets)
        native, hidden = _scores_and_states(scorer.scoring_model, ids, indices, labels)
        head = scorer.model.output_proj
        raw = _extract(hidden, ids, indices, labels, head, guard=guard)
        features, active, partitions = jax.tree.map(np.asarray, raw)
        delta = _changes(hidden, ids, indices, labels, head, 0, TEMPERATURE, None) if policy else None
        changes = None if delta is None else np.asarray(delta, np.float64)
    mass = cache_mass(partitions)
    if not np.isfinite(features).all() or (np.isnan(mass) != ~active[..., None, :]).any():
        raise ValueError("Invalid cache features or support")
    return Batch(np.asarray(native), features, active, np.nan_to_num(mass)), changes


# Two native statistics, eight semantic, seven lexical, one shared.
FEATURES = 18
INPUTS = (
    [1] * FEATURES,
    [0] * FEATURES,
    [1] * 10 + [0] * 8,
    [1] * 2 + [0] * 8 + [1] * 7 + [0],
    [1] * FEATURES,
)
PRIOR_LOGIT = -5.0


class Gate(NamedTuple):
    down: np.ndarray
    shift: np.ndarray
    up: np.ndarray
    intercept: np.ndarray


def initial() -> Gate:
    """Initialize independent gates identically, with a small prior on each available cache."""
    n = len(BINDING)
    down = np.random.default_rng(SEED).normal(0, FEATURES**-0.5, (1, FEATURES, HIDDEN)).astype(np.float32)
    return Gate(
        down.repeat(n, axis=0),
        np.zeros((n, HIDDEN), np.float32),
        np.zeros((n, HIDDEN, 2), np.float32),
        np.full((n, 2), PRIOR_LOGIT, np.float32),
    )


@jax.jit
def coefficients(params: Gate, features, active):
    """Compute label-independent cache weights for each variant. Native keeps the remainder."""
    x = features[..., BINDING, :].clip(-8, 8) * jnp.asarray(INPUTS, dtype=jnp.float32)
    hidden = jax.nn.silu(jnp.einsum("...kf,kfh->...kh", x, params.down) + params.shift)
    logits = jnp.einsum("...kh,khe->...ke", hidden, params.up) + params.intercept
    available = active[..., None, :] & jnp.asarray(ALLOWED, dtype=bool)
    scores = jnp.where(available, logits, -jnp.inf)
    all_scores = jnp.concatenate((jnp.zeros_like(scores[..., :1]), scores), axis=-1)
    return MAX_WEIGHT * jax.nn.softmax(all_scores, axis=-1)[..., 1:]


def _loss(params, batch, weight):
    cache = coefficients(params, batch.features, batch.active)
    native = batch.native[..., None] + jnp.log1p(-cache.sum(axis=-1))
    mass = (cache * batch.mass[..., BINDING, :]).sum(axis=-1)
    # On a miss the cache has exactly zero probability. Keep log's derivative
    # finite even on devices that flush subnormal FP32 numbers to zero.
    safe = jnp.where(mass > 0, mass, 1)
    log_mass = jnp.where(mass > 0, jnp.log(safe), -jnp.inf)
    logps = jnp.logaddexp(native, log_mass)
    return -jnp.average(logps, axis=0, weights=weight).sum()


def predictions(params: Gate, batch: Batch, changes: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Mix cache probabilities with native, then repeat with each frozen corrected model, in nats."""
    weights = np.asarray(coefficients(params, batch.features, batch.active), np.float64)
    total = weights.sum(axis=-1)
    mass = (weights * batch.mass[..., BINDING, :]).sum(axis=-1)
    cached = np.log(mass, out=np.full_like(mass, -np.inf), where=mass > 0)
    native = batch.native.astype(np.float64)[..., None]
    base = native + np.log1p(-total)
    mixed = np.logaddexp(base, cached)
    logps = np.concatenate((native, mixed), axis=-1)
    if not np.isfinite(logps).all() or logps.max() > 1e-4:
        raise ValueError("Invalid probabilities under the joint cache")
    if changes is None:
        return logps, None
    original = changes[..., None, :]
    corrected = np.logaddexp(base[..., None] - original, cached[..., None])
    if not np.isfinite(corrected).all() or corrected.max() > 1e-4:
        raise ValueError("Invalid corrected cache predictions")
    delta = np.where(total[..., None] > 0, mixed[..., None] - corrected, original)
    return logps, np.concatenate((original, delta), axis=-2)


def fit(batch: Batch, weights: np.ndarray, train_rows: int) -> tuple[Gate, dict]:
    """Fit all five interventions on the same predictor samples, holding back whole documents."""
    if not 0 < train_rows < len(weights) or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("Require positively weighted examples and a separate diagnostic split")
    train = Batch(*(v[:train_rows].reshape(-1, *v.shape[2:]) for v in batch))
    w = weights[:train_rows].reshape(-1)
    opt = optax.adam(RATE)

    @jax.jit
    def step(params, state, examples, weight):
        grads = jax.grad(_loss)(params, examples, weight)
        updates, state = opt.update(grads, state, params)
        return optax.apply_updates(params, updates), state

    params = initial()
    state = opt.init(params)
    rng = np.random.default_rng(SEED)
    for _ in range(EPOCHS):
        order = rng.permutation(len(w))
        for i in range(0, len(w), BATCH):
            index = order[i : i + BATCH]
            params, state = step(params, state, Batch(*(v[index] for v in train)), w[index])

    held = Batch(*(v[train_rows:] for v in batch))
    scores, _ = predictions(params, held)
    gates = np.asarray(coefficients(params, held.features, held.active))
    report = {}
    for j, name in enumerate(VARIANTS[1:]):
        weight = weights[train_rows:]
        report[name] = dict(
            nats_change=float(np.average(held.native - scores[..., j + 1], weights=weight)),
            semantic=float(np.average(gates[..., j, 0], weights=weight)),
            lexical=float(np.average(gates[..., j, 1], weights=weight)),
        )
    return jax.tree.map(np.asarray, params), report
