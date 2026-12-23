# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import log_softmax, softmax

from .conditional_bias import _changes_shard, predict
from .conditional_report import ARMS
from .native import target_states
from .residual_report import GUARD
from .test_continuous_cache import TinyScorer


@pytest.fixture(scope="module")
def scorer():
    return TinyScorer()


def _batch(scorer):
    tokens = np.array([[2, 4, 4, 2, 4, 5, 3, 1, 2, 6, 4, 4, 5, 8, 2, 7]], dtype=np.int32)
    tokens = tokens + np.arange(4 * scorer.mesh.size, dtype=np.int32)[:, None] % 4
    positions = np.array([[9, 10, 11], [3, 4, 5], [6, 7, 0], [0, 0, 0]], dtype=np.int32)
    positions = np.tile(np.pad(positions, ((0, 0), (0, 5))), (scorer.mesh.size, 1))
    targets = np.take_along_axis(tokens, positions + 1, axis=1)
    return tokens, positions, targets


def _reference(states, head, tokens, positions, targets, guard, temperature):
    logits = states @ head
    stop = positions[0] - guard
    past = softmax(logits[:stop], axis=-1)
    actual = np.eye(head.shape[1])[tokens[1 : stop + 1]]
    global_bias = np.log((actual.sum(axis=0) + 0.5) / (past.sum(axis=0) + 0.5))
    unit = states / np.linalg.norm(states, axis=-1, keepdims=True)
    expected, entropy = [], []
    for position, label in zip(positions, targets, strict=True):
        mass = softmax(temperature * (unit[:stop] @ unit[position]))
        weights = mass / (mass @ mass)
        local = np.log((weights @ actual + 0.5) / (weights @ past + 0.5))
        biases = np.stack(
            [
                0.25 * (global_bias + local),
                0.125 * (global_bias + local),
                0.25 * local,
                0.5 * local,
                0.5 * global_bias,
                0.25 * global_bias,
            ]
        )
        base = log_softmax(logits[position])[label]
        corrected = log_softmax(logits[position] + biases, axis=-1)
        expected.append((base - corrected[:, label]) / np.log(2))
        entropy.append(-np.sum(np.exp(corrected) * corrected, axis=-1) / np.log(2))
    return np.asarray(expected), np.asarray(entropy)


@pytest.mark.timeout(180)
@pytest.mark.parametrize(("guard", "temperature"), [(3, 16.0), (0, 32.0)])
def test_all_six_corrections_against_direct_fp64_softmax_for_padded_native_predictions(scorer, guard, temperature):
    tokens, positions, targets = _batch(scorer)
    logps, changes = predict(scorer, tokens, positions, targets, guard=guard, temperature=temperature)
    arm = "primary" if guard else "blend_0125"
    _, detailed = predict(
        scorer, tokens, positions, targets, guard=guard, temperature=temperature, entropy_coefficient=ARMS[arm][0]
    )
    np.testing.assert_allclose(detailed[..., :-1], changes, atol=2e-6)
    np.testing.assert_array_equal(logps, scorer.score(tokens, positions, targets))
    # Rows starting inside the guard keep an empty bank even for later queries.
    np.testing.assert_array_equal(changes[positions[:, 0] <= guard], 0)
    np.testing.assert_array_equal(changes[positions == 0], 0)
    indices = np.broadcast_to(np.arange(tokens.shape[1], dtype=np.int32), tokens.shape)
    with jax.set_mesh(scorer.mesh):
        hidden = target_states(
            scorer.model, jax.device_put(tokens, scorer.sharding), jax.device_put(indices, scorer.sharding)
        )
    states = np.asarray(hidden, dtype=np.float64)
    head = np.asarray(scorer.model.output_proj, dtype=np.float64)
    for row in np.flatnonzero(positions[:, 0] > guard):
        n = np.count_nonzero(positions[row])
        expected, entropy = _reference(
            states[row],
            head,
            tokens[row],
            positions[row, :n],
            targets[row, :n],
            guard,
            temperature,
        )
        np.testing.assert_allclose(changes[row, :n], expected, atol=2e-6)
        np.testing.assert_allclose(detailed[row, :n, -1], entropy[:, tuple(ARMS).index(arm)], atol=2e-6)


@pytest.mark.timeout(180)
def test_immediate_successor_and_later_suffix_are_invisible_to_each_query(scorer):
    tokens, positions, targets = _batch(scorer)
    base, delta = predict(scorer, tokens, positions, targets, guard=0, entropy_coefficient=0.125)
    _, relabeled = predict(scorer, tokens, positions, targets + 1, guard=0, entropy_coefficient=0.125)
    np.testing.assert_array_equal(relabeled[..., -1], delta[..., -1])
    for i in range(3):
        changed = tokens.copy()
        changed[::4, positions[0, i] + 1 :] += 7
        alternative, effect = predict(scorer, changed, positions, targets, guard=0, entropy_coefficient=0.125)
        np.testing.assert_array_equal(alternative[:, : i + 1], base[:, : i + 1])
        np.testing.assert_array_equal(effect[:, : i + 1], delta[:, : i + 1])
        np.testing.assert_array_equal(effect[2::4], delta[2::4])


@pytest.mark.timeout(180)
def test_empty_bank_still_reports_the_native_predictive_entropy(scorer):
    tokens, positions, _ = _batch(scorer)
    labels = np.tile(np.arange(scorer.model.config.vocab_size, dtype=np.int32), (len(tokens), 1))
    positions = np.broadcast_to(positions[:, :1], labels.shape)
    logps, effects = predict(scorer, tokens, positions, labels, guard=GUARD, entropy_coefficient=0.25)
    expected = -np.sum(np.exp(logps) * logps, axis=-1) / np.log(2)
    np.testing.assert_array_equal(effects[..., :-1], 0)
    np.testing.assert_allclose(effects[:, 0, -1], expected, atol=2e-6)


@pytest.mark.parametrize("guard", [3, GUARD])
def test_uniform_kernel_counts_partial_block_and_excludes_the_first_guarded_successor(guard):
    width = guard + 270
    tokens = np.full((1, width), 2, dtype=np.int32)
    tokens[:, 1:257] = 0
    tokens[:, 257] = 1
    positions = np.array([[guard + 257, guard + 258, guard + 259]], dtype=np.int32)
    labels = np.array([[0, 1, 2]], dtype=np.int32)
    states = jnp.ones((1, width, 4), dtype=jnp.bfloat16)
    head = jnp.zeros((4, 3), dtype=jnp.bfloat16)
    changes = jax.jit(_changes_shard)(states, tokens, positions, labels, head, guard)
    bias = np.log((np.array([256, 1, 0]) + 0.5) / (257 / 3 + 0.5))
    scales = np.array([sum(pair) for pair in ARMS.values()])
    expected = -np.log(3) - log_softmax(np.outer(bias, scales), axis=0)
    np.testing.assert_allclose(np.asarray(changes)[0], expected, atol=2e-6)


def test_262k_bank_uses_all_prompt_blocks_and_stops_before_the_target():
    width = 262_144
    first = width - 241
    # Exact uniform probabilities and kernel weights isolate long indexing.
    tokens = np.zeros((1, width), dtype=np.int32)
    tokens[0, 65_537:131_073] = 1
    tokens[0, 131_073 : first + 1] = 2
    tokens[0, first + 1 :] = 3
    positions = np.arange(first, first + 4, dtype=np.int32)[None]
    labels = np.arange(4, dtype=np.int32)[None]
    states = jnp.zeros((1, width, 4), dtype=jnp.bfloat16)
    head = jnp.zeros((4, 4), dtype=jnp.bfloat16)
    changes = jax.jit(_changes_shard)(states, tokens, positions, labels, head, 0)
    counts = np.array([65_536, 65_536, first - 131_072, 0])
    bias = np.log((counts + 0.5) / (first / 4 + 0.5))
    expected = -np.log(4) - log_softmax(np.outer(bias, np.sum(list(ARMS.values()), axis=1)), axis=0)
    np.testing.assert_allclose(np.asarray(changes)[0], expected, atol=2e-6)
