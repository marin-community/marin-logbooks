# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import log_softmax, softmax

from .native import target_states
from .residual_bias import _bank_shard, _donors, effects, predict
from .residual_report import GUARD, STRENGTHS
from .test_continuous_cache import TinyScorer


@pytest.fixture(scope="module")
def scorer():
    return TinyScorer()


def _inputs(scorer):
    tokens = np.array([[2, 4, 4, 2, 4, 5, 3, 1, 2, 6, 4, 4, 5, 8, 2, 7]], dtype=np.int32)
    tokens = tokens + np.arange(2 * scorer.mesh.size, dtype=np.int32)[:, None] % 4
    positions = np.tile(np.array([[9, 10, 11], [3, 4, 5]], dtype=np.int32), (scorer.mesh.size, 1))
    targets = np.take_along_axis(tokens, positions + 1, axis=1)
    return tokens, positions, targets


@pytest.mark.timeout(180)
def test_native_and_corrected_losses_match_full_fp64_distributions(scorer):
    tokens, positions, targets = _inputs(scorer)
    batch = predict(scorer, tokens, positions, targets, guard=3)
    np.testing.assert_array_equal(batch.logps, scorer.score(tokens, positions, targets))
    foreign = np.roll(batch.bias, 1, axis=-1)
    change = effects(scorer, batch, foreign)
    # The second row's first predictor is on the guard boundary. Later targets cannot grow its bank.
    np.testing.assert_array_equal(change[1::2], 0)
    indices = np.broadcast_to(np.arange(tokens.shape[1], dtype=np.int32), tokens.shape)
    with jax.set_mesh(scorer.mesh):
        states = target_states(
            scorer.model, jax.device_put(tokens, scorer.sharding), jax.device_put(indices, scorer.sharding)
        )
    logits = np.asarray(states, dtype=np.float64) @ np.asarray(scorer.model.output_proj, dtype=np.float64)
    for row in range(0, len(tokens), 2):
        expected = softmax(logits[row, :6], axis=-1).sum(axis=0)
        observed = np.bincount(tokens[row, 1:7], minlength=logits.shape[-1])
        own = np.log((observed + 0.5) / (expected + 0.5))
        np.testing.assert_allclose(batch.bias[row], own, atol=5e-7)
        for i, (position, label) in enumerate(zip(positions[row], targets[row], strict=True)):
            for arm, bias in enumerate([own, np.roll(own, 1)]):
                scales = np.array([-1e-5, 0, 1e-5, *STRENGTHS])
                adjusted = logits[row, position] + np.outer(scales, bias)
                losses = -log_softmax(adjusted, axis=1)[:, label] / np.log(2)
                reference = np.r_[(losses[2] - losses[0]) / 2e-5, losses[3:] - losses[1]]
                np.testing.assert_allclose(change[row, i, arm], reference, atol=2e-6)


@pytest.mark.timeout(180)
def test_immediate_successor_changes_neither_prediction_nor_bank(scorer):
    tokens, positions, labels = _inputs(scorer)
    base = predict(scorer, tokens, positions, labels, guard=3)
    changed = tokens.copy()
    changed[::2, 10:] += 5
    second = predict(scorer, changed, positions, labels, guard=3)
    np.testing.assert_array_equal(base.bias, second.bias)
    np.testing.assert_array_equal(base.logps[:, 0], second.logps[:, 0])
    np.testing.assert_array_equal(effects(scorer, base, base.bias)[:, 0], effects(scorer, second, second.bias)[:, 0])
    changed[::2, 7:] += 2
    excluded = predict(scorer, changed, positions, labels, guard=3)
    np.testing.assert_array_equal(excluded.bias, base.bias)
    changed[::2, 6] += 1
    included = predict(scorer, changed, positions, labels, guard=3)
    assert not np.array_equal(included.bias, base.bias)


def test_16k_guard_counts_successors_through_partial_projection_block():
    width = GUARD + 512
    tokens = np.full((1, width), 2, dtype=np.int32)
    tokens[:, 1:257] = 0
    tokens[:, 257] = 1
    states = jnp.ones((1, width, 4), dtype=jnp.bfloat16)
    head = jnp.zeros((4, 3), dtype=jnp.bfloat16)
    positions = np.array([[GUARD + 257, GUARD + 258, 0]], dtype=np.int32)
    _, bias = jax.jit(_bank_shard)(states, tokens, positions, head, GUARD)
    expected = np.log((np.array([256, 1, 0]) + 0.5) / (257 / 3 + 0.5))
    np.testing.assert_allclose(np.asarray(bias)[0], expected, atol=5e-7)


def test_permutation_preserves_domain_and_window_with_odd_cohorts():
    keys = [(source, str(i), cap) for source in ("book", "code") for i in range(5) for cap in ("32k", "full")]
    banks = {key: np.zeros(2) for key in keys}
    donors = _donors(banks)
    assert donors == _donors(dict(reversed(banks.items())))
    assert set(donors.values()) == set(keys)
    for (source, uid, cap), (other, donor, window) in donors.items():
        assert source == other and uid != donor and cap == window
