# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.sharding import compact_grug_mesh
from scipy.special import log_softmax, softmax

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer

from . import conditional_bias
from .native import BATCH_AXES, COMPUTE_POLICY, NativeScorer
from .prompt_newton import _moments_shard, _score_shard, predict, solve


def _features(states, logits, tokens, bank, positions):
    observed = np.eye(logits.shape[-1])[tokens[1 : bank + 1]]
    expected = softmax(logits[:bank], axis=-1)
    unit = states / np.linalg.norm(states, axis=-1, keepdims=True)
    mass = softmax(16 * unit[positions] @ unit[:bank].T, axis=-1)
    weights = mass / np.sum(mass**2, axis=-1, keepdims=True)
    global_bias = np.log((observed.sum(axis=0) + 0.5) / (expected.sum(axis=0) + 0.5))
    conditional = np.log((weights @ observed + 0.5) / (weights @ expected + 0.5))
    g = np.broadcast_to(global_bias, conditional.shape)
    return np.stack(
        [np.maximum(g, 0), np.minimum(g, 0), np.maximum(conditional, 0), np.minimum(conditional, 0)], axis=-1
    )


@pytest.mark.parametrize("coefficient", [0.125, 0.25])
def test_full_vocabulary_newton_step_and_rebuilt_bank_match_fp64(coefficient):
    rng = np.random.default_rng(123)
    first, vocab = 791, 11
    states = rng.normal(size=(810, 7)).astype(np.float32)
    head = rng.normal(scale=0.23, size=(7, vocab)).astype(np.float32)
    tokens = rng.integers(vocab, size=len(states), dtype=np.int32)
    gradient, hessian = jax.jit(_moments_shard)(states[None], tokens[None], np.array([first]), head, coefficient)
    theta = solve(gradient, hessian, coefficient)

    # Direct FP64 enumeration over labels and vocabulary. Include the final prompt
    # label, exclude every held-out pair from the calibration counts.
    states64 = states.astype(np.float64)
    logits = states64 @ head
    bank = first - 512
    indices = np.arange(bank, first)
    f = _features(states64, logits, tokens, bank, indices)
    probabilities = softmax(logits[indices] + coefficient * f.sum(axis=-1), axis=-1)
    mean = np.einsum("qv,qvi->qi", probabilities, f)
    g = np.sum(f[np.arange(512), tokens[indices + 1]] - mean, axis=0)
    h = np.einsum("qv,qvi,qvj->ij", probabilities, f, f) - mean.T @ mean
    np.testing.assert_allclose(gradient[0], g, atol=3e-5, rtol=3e-6)
    np.testing.assert_allclose(hessian[0], h, atol=3e-5, rtol=3e-6)
    expected = np.array([np.clip(coefficient + np.linalg.solve(h + k * np.eye(4), g), 0, 0.5) for k in (64, 256)])
    np.testing.assert_allclose(theta[0], expected, atol=1e-6)

    # Repeat the same predictor across every label to test normalization,
    # including both fitted variants and all six fixed controls.
    positions = np.full((1, vocab), first, np.int32)
    changes = np.asarray(
        jax.jit(_score_shard)(states[None], tokens[None], positions, np.arange(vocab)[None], head, theta)
    )[0]
    native = log_softmax(logits[first])
    np.testing.assert_allclose(np.exp(native[:, None] - changes).sum(axis=0), 1, atol=1e-6)
    rebuilt = _features(states64, logits, tokens, first, [first])[0]
    expected_logps = log_softmax(logits[first, :, None] + rebuilt @ expected.T, axis=0)
    np.testing.assert_allclose(native[:, None] - changes[:, -2:], expected_logps, atol=2e-6)


class _CPUScorer(NativeScorer):
    def __init__(self):
        config = GrugModelConfig(
            vocab_size=32,
            hidden_dim=16,
            intermediate_dim=8,
            shared_expert_intermediate_dim=8,
            num_experts=4,
            num_experts_per_token=2,
            num_layers=1,
            num_heads=2,
            num_kv_heads=1,
            head_dim=8,
            max_seq_len=640,
            sliding_window=4,
            global_every=1,
            initializer_std=0.1,
            attention_implementation="reference",
            moe_implementation="scatter",
            sconv=True,
        )
        self.mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
        self.sharding = NamedSharding(self.mesh, P(BATCH_AXES, None))
        with jax.set_mesh(self.mesh):
            self.model = COMPUTE_POLICY.cast_to_compute(Transformer.init(config, key=jax.random.key(123)))
        self.query_params = None


@pytest.mark.timeout(180)
def test_native_fixed_parity_and_prompt_only_fit_with_padding_and_other_documents():
    scorer = _CPUScorer()
    positions = np.array([[530, 531, 532, 0], [512, 513, 514, 0], [520, 521, 0, 0], [0, 0, 0, 0]], np.int32)
    positions = np.tile(positions, (scorer.mesh.size, 1))
    tokens = np.random.default_rng(127).integers(32, size=(len(positions), 560), dtype=np.int32)
    labels = np.take_along_axis(tokens, positions + 1, axis=1)
    baseline, fixed = conditional_bias.predict(scorer, tokens, positions, labels, guard=0)
    result = predict(scorer, tokens, positions, labels, coefficient=0.25)
    np.testing.assert_array_equal(result.logps, baseline)
    np.testing.assert_array_equal(result.fixed, fixed)
    np.testing.assert_array_equal(result.delta_bits[positions == 0], 0)
    empty = positions[:, 0] <= 512
    np.testing.assert_array_equal(result.theta[empty], 0.25)
    for i in range(2):
        np.testing.assert_array_equal(result.delta_bits[empty, :, i], fixed[empty, :, 0])
    assert np.any(result.theta[~empty] != 0.25)

    # Change every scored label, the teacher-forced suffix, padding and all
    # neighboring documents. Only row zero's own prompt is left intact.
    changed = (tokens + 7) % 32
    changed[0, :531] = tokens[0, :531]
    changed_labels = np.take_along_axis(changed, positions + 1, axis=1)
    altered = predict(scorer, changed, positions, changed_labels, coefficient=0.25)
    np.testing.assert_array_equal(altered.theta[0], result.theta[0])
    changed[0, 531] = tokens[0, 531]
    changed_labels[0, 0] = labels[0, 0]
    later = predict(scorer, changed, positions, changed_labels, coefficient=0.25)
    np.testing.assert_array_equal(later.delta_bits[0, 0], result.delta_bits[0, 0])


def test_one_bad_shard_fails_before_clipping():
    gradient = np.array([[1000.0, -1000.0, 0, 0], [0, 0, 0, 0]])
    curvature = np.zeros((2, 4, 4))
    fitted = solve(gradient, curvature, 0.25)
    np.testing.assert_array_equal(fitted[0, 0], [0.5, 0.0, 0.25, 0.25])
    curvature[-1, 2, 3] = np.nan
    with pytest.raises(ValueError, match="Nonfinite calibration"):
        solve(gradient, curvature, 0.25)


@pytest.mark.timeout(180)
def test_one_long_document_per_device_has_the_same_fixed_predictions():
    scorer = _CPUScorer()
    positions = np.tile(np.array([[530, 531, 0, 0]], dtype=np.int32), (scorer.mesh.size, 1))
    tokens = np.random.default_rng(1234).integers(32, size=(len(positions), 560), dtype=np.int32)
    labels = np.take_along_axis(tokens, positions + 1, axis=1)
    baseline, fixed = conditional_bias.predict(scorer, tokens, positions, labels, guard=0)
    calibrated = predict(scorer, tokens, positions, labels, coefficient=0.125)
    np.testing.assert_array_equal(calibrated.logps, baseline)
    np.testing.assert_array_equal(calibrated.fixed, fixed)
    assert np.any(calibrated.theta != 0.125)
