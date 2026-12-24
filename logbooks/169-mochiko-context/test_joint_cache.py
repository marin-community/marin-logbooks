# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import log_softmax, softmax

from . import conditional_bias
from .continuous_cache import _probabilities as cache_mass
from .gated_cache import FEATURES, VARIANTS, Batch, _loss, _tile, coefficients, extract, fit, initial, predictions
from .joint_cache import RECIPE, archive, predict, restore
from .native import TOKENIZER_REVISION
from .testing_native import TinyScorer


def _reference(tokens, states, pos, guard, vocab, rotated):
    """Independent prefix-only FP64 distributions over all possible labels."""
    count = pos - guard
    labels = tokens[1 : count + 1]
    if rotated:
        labels = np.roll(labels, -(count // 2))
    unit = states.astype(np.float64)
    unit /= np.linalg.norm(unit, axis=-1, keepdims=True)
    cosine = unit[:count] @ unit[pos]
    best = np.argsort(-cosine, kind="stable")[:64]
    semantic = np.bincount(labels[best], weights=softmax(32 * cosine[best]), minlength=vocab)
    lengths = np.zeros(count, np.int32)
    for j in range(count):
        while lengths[j] < min(16, j + 1) and tokens[pos - lengths[j]] == tokens[j - lengths[j]]:
            lengths[j] += 1
    ties = lengths == lengths.max()
    lexical = np.bincount(labels[ties], minlength=vocab) / ties.sum()
    return np.stack((semantic, lexical), axis=-1)


def test_true_and_rotated_experts_and_all_gates_normalize_over_the_vocabulary():
    rng = np.random.default_rng(504)
    vocab, pos, guard = 19, 127, 9
    tokens = rng.integers(0, 10, (1, 150), dtype=np.int32)
    for j, label in zip([12, 39, 68, 91], [4, 4, 7, 2], strict=True):
        tokens[0, j - 3 : j + 2] = [16, 11, 12, 13, label]
    # The longer match exactly at the guard boundary must be invisible.
    for j in (pos - guard, pos):
        tokens[0, j - 3 : j + 2] = [17, 11, 12, 13, 18]
    states = rng.normal(size=(1, 150, 16)).astype(np.float32)
    unit = states / np.linalg.norm(states, axis=-1, keepdims=True)
    labels = np.arange(vocab, dtype=np.int32)[None]
    positions = np.full_like(labels, pos)
    native = log_softmax(rng.normal(size=(1, vocab)))
    p = np.broadcast_to(np.exp(native[:, None]), (1, vocab, vocab))
    values = jax.jit(_tile)(*map(jnp.asarray, (tokens, unit, positions, p, labels)), guard)
    features, active, partitions = map(np.asarray, values)
    mass = cache_mass(partitions)
    np.testing.assert_array_equal(features, np.repeat(features[:, :1], vocab, axis=1))
    expected = np.stack([_reference(tokens[0], states[0], pos, guard, vocab, r) for r in [False, True]], axis=1)
    np.testing.assert_allclose(mass[0], expected, atol=2e-6)
    np.testing.assert_array_equal(mass[0, [2, 4, 7, 18], 0, 1], [0.25, 0.5, 0.25, 0])

    gate = initial()
    gate = gate._replace(
        up=rng.normal(0, 0.2, gate.up.shape).astype(np.float32), intercept=np.zeros_like(gate.intercept)
    )
    weights = np.asarray(coefficients(gate, features, active))
    np.testing.assert_array_equal(weights, np.repeat(weights[:, :1], vocab, axis=1))
    assert np.max(weights.sum(axis=-1)) <= 0.5
    np.testing.assert_array_equal(weights[..., 2, 1], 0)
    np.testing.assert_array_equal(weights[..., 3, 0], 0)

    data = Batch(native, features, active, mass)
    corrected = log_softmax(rng.normal(size=(1, vocab, 6)), axis=1)
    logps, delta = predictions(gate, data, native[..., None] - corrected)
    assert delta is not None
    np.testing.assert_array_equal(logps[..., 0], native)
    np.testing.assert_allclose(np.exp(logps).sum(axis=1), 1, atol=2e-6)
    np.testing.assert_allclose(np.exp(logps[..., None] - delta).sum(axis=1), 1, atol=2e-6)
    for j, binding in enumerate((0, 0, 0, 0, 1)):
        a = weights[0, 0, j]
        cache = expected[:, binding] @ a
        want = (1 - a.sum()) * np.exp(native[0]) + cache
        np.testing.assert_allclose(np.exp(logps[0, :, j + 1]), want, atol=2e-6)
        policy = (1 - a.sum()) * np.exp(corrected[0]) + cache[:, None]
        np.testing.assert_allclose(np.exp(logps[0, :, j + 1, None] - delta[0, :, j + 1]), policy, atol=2e-6)
    weight = np.arange(1, vocab + 1, dtype=np.float32)
    observed = _loss(gate, Batch(*(v[0] for v in data)), weight)
    np.testing.assert_allclose(observed, -np.average(logps[0, :, 1:], weights=weight, axis=0).sum(), rtol=1e-6)


def test_learning_uses_hits_and_misses_but_never_diagnostic_labels():
    rows, queries = 40, 512
    hit = np.arange(queries) % 2 == 0
    features = np.zeros((rows, queries, 2, FEATURES), np.float32)
    features[:, :, 0, 2] = np.where(hit, 4, -4)
    features[:, :, 0, 10] = -features[:, :, 0, 2]
    mass = np.zeros((rows, queries, 2, 2))
    mass[:, :, 0, 0] = hit
    mass[:, :, 0, 1] = ~hit
    native = np.full((rows, queries), -np.log(2), dtype=np.float32)
    data = Batch(native, features, np.ones((rows, queries, 2), bool), mass)
    weights = np.ones_like(native)
    gate, report = fit(data, weights, 35)
    assert report["joint"]["nats_change"] < -0.03
    assert report["constant"]["nats_change"] >= -1e-6
    assert report["rotated"]["nats_change"] > 0
    mass[35:, :, 0] = 1 - mass[35:, :, 0]
    other, reversed_report = fit(data, weights, 35)
    assert reversed_report["joint"]["nats_change"] > 0
    for a, b in zip(gate, other, strict=True):
        np.testing.assert_array_equal(a, b)
    model = dict(stage="ctx65k", tokenizer_revision=TOKENIZER_REVISION)
    blob = archive(gate, dict(recipe=RECIPE, model=model))
    digest = hashlib.sha256(blob).hexdigest()
    restored, _ = restore(blob, digest)
    for a, b in zip(gate, restored, strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="archive changed"):
        restore(blob + b"corrupt", digest)


@pytest.mark.timeout(180)
def test_native_prefix_invariance_empty_bank_and_cost_of_a_miss():
    scorer = TinyScorer()
    ids = np.array([[1, 2, 3, 1, 2, 7, 8, 1, 2, 3, 17, 10, 11, 12, 13, 14]] * scorer.mesh.size, np.int32)
    at = np.array([[3, 4, 8, 10] * 8 + [8, 0]] * len(ids), np.int32)
    targets = np.take_along_axis(ids, at + 1, axis=1)
    inputs = ids, at, targets
    native, policy = conditional_bias.predict(scorer, *inputs, guard=0)
    gate = initial()._replace(intercept=np.zeros_like(initial().intercept))
    short, short_policy = predict(scorer, gate, inputs, policy=True)
    np.testing.assert_array_equal(short, np.repeat(native[..., None], len(VARIANTS), axis=-1))
    np.testing.assert_array_equal(short_policy, np.repeat(policy[:, :, None], len(VARIANTS), axis=2))

    data, changes = extract(scorer, *inputs, guard=3, policy=True)
    assert changes is not None
    np.testing.assert_array_equal(data.native, native)
    np.testing.assert_allclose(changes / np.log(2), policy, atol=2e-6)
    scores, delta = predictions(gate, data, changes)
    assert delta is not None
    empty = at <= 3
    np.testing.assert_array_equal(scores[empty], short[empty])
    np.testing.assert_array_equal(delta[empty], np.repeat(changes[empty, None], len(VARIANTS), axis=1))
    # At 4 only x[1] can be copied. All semantic votes miss, and no two-token suffix exists.
    np.testing.assert_array_equal(data.active[0, 1], [True, False])
    assert not data.mass[0, 1].any()
    np.testing.assert_allclose(scores[0, 1, 1], native[0, 1] + np.log(0.75), atol=1e-7)
    assert scores[0, 1, 4] == native[0, 1]
    assert data.mass[0, 2, 0, 1] == 0.5

    # Neither the changed next token nor a relabeling can alter any earlier query's gate.
    changed = ids.copy()
    changed[:, 9:] += 17
    altered, _ = extract(scorer, changed, at, targets + 17, guard=3)
    prefix = at <= 8
    np.testing.assert_array_equal(data.features[prefix], altered.features[prefix])
    np.testing.assert_array_equal(data.active[prefix], altered.active[prefix])
    assert not altered.mass[0, 2].any()
