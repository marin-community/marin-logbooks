# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Learn bounded logit corrections with the exact sparse likelihood, including misses."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .bonus_features import Evidence, Policy

SEED = 169
RATE = 0.003
EPOCHS = 6
BATCH = 1024
HIDDEN = 16
BOUND = 3.0
VARIANTS = ("native", "learned", "placebo", "constant")
BINDINGS = (0, 1, 0)  # The constant control uses the original candidates.


class Params(NamedTuple):
    down: np.ndarray
    shift: np.ndarray
    up: np.ndarray
    intercept: np.ndarray
    constant: np.ndarray


def initial(features: int) -> Params:
    """Start both networks identically and all logit corrections at zero."""
    down = np.random.default_rng(SEED).normal(0, features**-0.5, (1, features, HIDDEN)).astype(np.float32)
    zeros = np.zeros((2, 1, HIDDEN), dtype=np.float32)
    return Params(down.repeat(2, axis=0), zeros, zeros.copy(), np.zeros((2, 1), np.float32), np.array(0, np.float32))


@jax.jit
def bonuses(params: Params, features):
    """One bonus per unique candidate for each non-native variant."""
    hidden = jax.nn.silu(jnp.einsum("...kmf,kfh->...kmh", features, params.down) + params.shift)
    logits = jnp.sum(hidden * params.up, axis=-1) + params.intercept
    constant = jnp.broadcast_to(params.constant, logits[..., :1, :].shape)
    return BOUND * jnp.tanh(jnp.concatenate((logits, constant), axis=-2) / BOUND)


def _risk(params, evidence, weight):
    b = bonuses(params, evidence.features)
    p = evidence.probability[..., BINDINGS, :]
    hit = evidence.hit[..., BINDINGS, :]
    # For logits z+b the partition ratio is 1 + sum_v p(v) * expm1(b(v)).
    # Every scored label pays this term, including labels outside the candidate set.
    nll_delta = jnp.log1p(jnp.sum(p * jnp.expm1(b), axis=-1)) - jnp.sum(hit * b, axis=-1)
    by_variant = jnp.average(nll_delta, axis=0, weights=weight)
    return by_variant.sum(), by_variant


def fit_head(
    evidence: Evidence,
    weights: np.ndarray,
    *,
    train_rows: int,
) -> tuple[Params, dict]:
    """Train on the first rows and report the final model on held-out *rows*, without model selection."""
    rows, queries = weights.shape
    stop = train_rows * queries
    if not 0 < train_rows < rows or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("Expected positive training weights with at least one held-out row")
    x = jax.tree.map(lambda value: value.reshape(rows * queries, *value.shape[2:]), evidence)
    w = weights.reshape(-1)
    opt = optax.adam(RATE)

    @jax.jit
    def step(params, state, batch, weight):
        (_, _), grads = jax.value_and_grad(_risk, has_aux=True)(params, batch, weight)
        updates, state = opt.update(grads, state, params)
        return optax.apply_updates(params, updates), state

    params = initial(x.features.shape[-1])
    state = opt.init(params)
    rng = np.random.default_rng(SEED)
    for _ in range(EPOCHS):
        order = rng.permutation(stop)
        for i in range(0, stop, BATCH):
            index = order[i : i + BATCH]
            batch = Evidence(*(value[index] for value in x))
            params, state = step(params, state, batch, w[index])

    params = jax.tree.map(np.asarray, params)
    _, delta = _risk(params, jax.tree.map(lambda a: a[stop:], x), w[stop:])
    rate = np.average(x.hit[stop:].any(axis=-1), axis=0, weights=w[stop:])
    report = {
        name: dict(hit_rate=float(rate[binding]), nats_change=float(loss))
        for name, binding, loss in zip(VARIANTS[1:], BINDINGS, delta, strict=True)
    }
    return params, report


def predictions(
    params: Params, native: np.ndarray, evidence: Evidence, policy: Policy | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return [B, Q, variant] log probabilities and optional conditional NLL changes in nats."""
    b = np.asarray(bonuses(params, evidence.features), np.float64)
    growth = np.expm1(b)
    z = np.log1p(np.sum(evidence.probability[..., BINDINGS, :] * growth, axis=-1))
    label = np.sum(evidence.hit[..., BINDINGS, :] * b, axis=-1)
    base = native.astype(np.float64)[..., None]
    logps = np.concatenate((base, base + label - z), axis=-1)
    if not np.isfinite(logps).all() or logps.max() > 1e-4:
        raise ValueError("Invalid sparse probabilities")
    if policy is None:
        return logps, None
    corrected = policy.probability[..., BINDINGS, :]
    z_policy = np.log1p(np.einsum("...akm,...km->...ka", corrected, growth))
    delta = policy.change.astype(np.float64)[..., None, :]
    changes = np.concatenate((delta, delta + (z_policy - z[..., None])), axis=-2)
    if not np.isfinite(changes).all() or (logps[..., None] - changes).max() > 1e-4:
        raise ValueError("Invalid conditional sparse probabilities")
    return logps, changes
