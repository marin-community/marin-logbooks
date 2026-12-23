# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure how the frozen model already responds to distant history, then calibrate a sparse head.

Both heads use the same distant candidates. The contrast head also observes
the difference from one recent replay for those same predictor positions.
Calibration uses only training rows that neither head trained on.
"""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import brentq

from .bonus_features import GUARD, RECENT, Evidence, Policy, _conditional, candidates
from .bonus_model import Params, fit_head, predictions
from .continuous_cache import QUERY_BLOCK, _scores_and_states
from .native import BATCH_AXES, NativeScorer, target_states
from .residual_bias import _probabilities

QUERIES = 512
OFFSET = RECENT - QUERIES
FEATURES = 15
VARIANTS = ("native", "contrast", "control", "calibrated", "calibrated_control")


def replay(
    tokens: np.ndarray, positions: np.ndarray, *, offset: int = OFFSET
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replay the short prefix plus preceding continuation and measure repetition in the prefix alone."""
    count = positions.shape[1]
    start = positions[:, :1] - offset
    local = offset + np.arange(count, dtype=np.int32)
    n = np.count_nonzero(positions, axis=1, keepdims=True)
    keep = np.arange(count) < n
    if count > QUERIES or offset < 2 or np.any((start < 0) & (n > 0)):
        raise ValueError("Expected enough observed prefix and at most 512 queries")
    if not np.array_equal(positions, np.where(keep, start + local, 0)):
        raise ValueError("Expected contiguous predictors with right padding")
    # A fixed window aligns every training and evaluation query to the same
    # recent prefix length at ordinal zero. Padded rows never contribute.
    index = np.arange(offset + count)
    indices = start + index
    ids = np.take_along_axis(tokens, indices.clip(0, tokens.shape[1] - 1), axis=1)
    ids = np.where((n > 0) & (index < offset + n), ids, 0)
    grams = sliding_window_view(ids[:, : offset + 1], 3, axis=1)
    repeated = np.array([1 - len(np.unique(row, axis=0)) / len(row) for row in grams])
    return ids, np.where(keep, local, 0), repeated


def _contrast(p, recent, ids, mass):
    """Return five features about the native distribution before observing a label."""
    other = jnp.take_along_axis(recent, ids.clip(0), axis=-1)
    delta = jnp.log(mass.clip(1e-12)) - jnp.log(other.clip(1e-12))
    odds = delta + jnp.log((1 - other).clip(1e-7)) - jnp.log((1 - mass).clip(1e-7))
    tv = 0.5 * jnp.sum(jnp.abs(p - recent), axis=-1, keepdims=True)
    extra = jnp.stack(
        [
            delta.clip(-8, 8) / 2,
            odds.clip(-8, 8) / 2,
            mass - other,
            recent.max(axis=-1, keepdims=True) - other,
            jnp.broadcast_to(tv, mass.shape),
        ],
        axis=-1,
    )
    return jnp.where(ids[..., None] >= 0, extra, 0)


def _paired_shard(hidden, tokens, positions, labels, short, head, *, guard, policy):
    batch, count = positions.shape
    width = min(QUERY_BLOCK, count)
    states = hidden.astype(jnp.float32)
    unit = states * jax.lax.rsqrt(jnp.maximum(jnp.sum(states * states, axis=-1, keepdims=True), 1e-30))

    def block(inputs):
        index, local = inputs
        p = _probabilities(hidden[jnp.arange(batch)[:, None], index], head)
        recent = _probabilities(local, head)
        # Slot zero of the original extractor is always the true binding.
        ids, mass, base = (x[:, :, 0] for x in candidates(tokens, unit, index, p, guard))
        extra = _contrast(p, recent, ids, mass)
        augmented = jnp.concatenate((base, extra), axis=-1)
        control = jnp.concatenate((base, jnp.zeros_like(extra)), axis=-1)
        return ids, mass, jnp.stack((augmented, control), axis=2)

    def tiles(x):
        pad = [(0, 0), (0, -count % width)] + [(0, 0)] * (x.ndim - 2)
        return jnp.pad(x, pad).reshape(batch, -1, width, *x.shape[2:]).swapaxes(0, 1)

    result = jax.lax.map(block, (tiles(positions), tiles(short)))
    ids, mass, features = (x.swapaxes(0, 1).reshape(batch, -1, *x.shape[3:])[:, :count] for x in result)
    # Reuse the paired optimizer with identical supports in the two network slots.
    ids = jnp.repeat(ids[:, :, None], 2, axis=2)
    mass = jnp.repeat(mass[:, :, None], 2, axis=2)
    evidence = Evidence(features, mass, ids == labels[..., None, None])
    correction = _conditional(hidden, tokens, positions, labels, head, ids, mass) if policy else None
    return evidence, correction


@partial(jax.jit, static_argnames=("guard", "policy"))
def _paired(hidden, tokens, positions, labels, short, head, *, guard, policy):
    result = jax.shard_map(
        partial(_paired_shard, guard=guard, policy=policy),
        mesh=get_abstract_mesh(),
        in_specs=(P(BATCH_AXES),) * 5 + (P(),),
        out_specs=P(BATCH_AXES),
    )(hidden, tokens, positions, labels, short, reshard(head, P()))
    return jax.tree.map(lambda x: reshard(x, P()), result)


def extract(
    scorer: NativeScorer,
    tokens: np.ndarray,
    positions: np.ndarray,
    targets: np.ndarray,
    *,
    guard: int = GUARD,
    offset: int = OFFSET,
    policy: bool = False,
) -> tuple[np.ndarray, Evidence, Policy | None, np.ndarray]:
    """Extract candidate features from one long and one 4K forward on matching predictor tokens."""
    local, at, repetition = replay(tokens, positions, offset=offset)
    with jax.set_mesh(scorer.mesh):
        ids, indices, labels = scorer._inputs(tokens, positions, targets)
        prefix, index, _ = scorer._inputs(local, at, targets)
        short = target_states(scorer.scoring_model, prefix, index)
        native, hidden = _scores_and_states(scorer.scoring_model, ids, indices, labels)
        result = _paired(hidden, ids, indices, labels, short, scorer.model.output_proj, guard=guard, policy=policy)
        return np.asarray(native), *jax.tree.map(np.asarray, result), repetition


@dataclass(frozen=True)
class Gate:
    """Per-bin mixture weights, in contrast and control order."""

    cutoff: float
    low: tuple[float, float]
    high: tuple[float, float]

    def coefficients(self, repetition: np.ndarray) -> np.ndarray:
        return np.where(repetition[:, None] >= self.cutoff, self.high, self.low)


def _strength(log_ratio: np.ndarray, weight: np.ndarray) -> float:
    # Maximize sum w * log((1-a) + a * p_head/p_native) - a**2/2.
    # The quadratic shrinks toward native and keeps empty bins at zero.
    growth = np.expm1(log_ratio)

    def derivative(a):
        return np.sum(weight * growth / (1 + a * growth)) - a

    if derivative(0) <= 0:
        return 0.0
    if derivative(1) >= 0:
        return 1.0
    return float(brentq(derivative, 0, 1))


def calibrate(cutoff: float, repetition: np.ndarray, logps: np.ndarray, weights: np.ndarray) -> Gate:
    """Fit independent scalar mixtures on disjoint calibration rows, counting all hits and misses."""
    contrast = logps[..., 1] - logps[..., 0]
    control = logps[..., 2] - logps[..., 0]

    def fit_bin(mask):
        return _strength(contrast[mask], weights[mask]), _strength(control[mask], weights[mask])

    high = repetition >= cutoff
    return Gate(cutoff, fit_bin(~high), fit_bin(high))


def combine(
    gate: Gate, repetition: np.ndarray, logps: np.ndarray, changes: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Mix each candidate distribution with native, separately for every frozen conditional arm."""
    strength = gate.coefficients(repetition)[:, None, :]

    def mixture(scores, a):
        native = scores[:, :, :1]
        return native + np.log1p(a * np.expm1(scores[:, :, 1:3] - native))

    # The shared optimizer also fits a constant in slot three. Discard it here.
    mixed = mixture(logps, strength)
    result = np.concatenate((logps[:, :, :3], mixed), axis=2)
    if changes is None:
        return result, None
    corrected = mixture(logps[..., None] - changes, strength[..., None])
    return result, np.concatenate((changes[:, :, :3], mixed[..., None] - corrected), axis=2)


def fit(
    native: np.ndarray, evidence: Evidence, repetition: np.ndarray, weights: np.ndarray
) -> tuple[Params, Gate, dict]:
    """Train on the first six eighths of rows, calibrate on the next eighth, then diagnose on the rest."""
    count = len(native)
    reserved = count // 8
    if not reserved or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("Need at least eight fully supervised rows")
    split = count - 2 * reserved
    params, _ = fit_head(Evidence(*(v[:-reserved] for v in evidence)), weights[:-reserved], train_rows=split)
    cutoff = float(np.median(repetition[:split]))
    prefix = repetition[split:]
    logps, _ = predictions(params, native[split:], Evidence(*(v[split:] for v in evidence)), None)
    gate = calibrate(cutoff, prefix[:reserved], logps[:reserved], weights[split:-reserved])
    scored, _ = combine(gate, prefix[reserved:], logps[reserved:], None)
    loss = scored[..., :1] - scored

    def diagnostic(mask):
        if not np.any(mask):
            return dict(rows=0)
        mean = np.average(loss[mask].reshape(-1, len(VARIANTS)), axis=0, weights=weights[-reserved:][mask].reshape(-1))
        return dict(rows=int(mask.sum()), nats_change=dict(zip(VARIANTS, mean.tolist(), strict=True)))

    high = prefix[reserved:] >= cutoff
    report = dict(all_rows=diagnostic(np.ones(reserved, bool)), low=diagnostic(~high), high=diagnostic(high))
    return params, gate, report
