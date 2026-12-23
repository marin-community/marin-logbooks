# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.sharding import compact_grug_mesh
from scipy.special import log_softmax, softmax

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer

from .head_step import _losses_shard, predict
from .native import BATCH_AXES, COMPUTE_POLICY, NativeScorer, target_states
from .residual_report import GUARD


class _CPUScorer(NativeScorer):
    """Use generated model weights with native scoring and a CPU attention implementation."""

    def __init__(self):
        config = GrugModelConfig(
            vocab_size=64,
            hidden_dim=32,
            intermediate_dim=16,
            shared_expert_intermediate_dim=16,
            num_experts=4,
            num_experts_per_token=2,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            head_dim=8,
            max_seq_len=16,
            sliding_window=4,
            global_every=2,
            initializer_std=0.1,
            attention_implementation="reference",
            moe_implementation="scatter",
            sconv=True,
        )
        self.mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
        self.sharding = NamedSharding(self.mesh, P(BATCH_AXES, None))
        with jax.set_mesh(self.mesh):
            self.model = COMPUTE_POLICY.cast_to_compute(Transformer.init(config, key=jax.random.key(871)))
        self.query_params = None


@pytest.fixture(scope="module")
def scorer():
    return _CPUScorer()


def _batch(scorer):
    rng = np.random.default_rng(127)
    tokens = rng.integers(0, 64, size=(4 * scorer.mesh.size, 16), dtype=np.int32)
    positions = np.array([[9, 10, 11], [3, 4, 5], [6, 7, 0], [0, 0, 0]], dtype=np.int32)
    positions = np.tile(np.pad(positions, ((0, 0), (0, 5))), (scorer.mesh.size, 1))
    targets = np.take_along_axis(tokens, positions + 1, axis=1)
    return tokens, positions, targets


def _explicit_sgd(states, head, successors, positions, targets):
    """Materialize both FP64 parameter updates and normalize each new vocabulary distribution."""
    states = np.asarray(states, dtype=np.float64)
    head = np.asarray(head, dtype=np.float64)
    count = len(successors)
    h = states[:count]
    norm = np.mean(np.linalg.norm(h, axis=1) ** 2)
    residual = softmax(h @ head, axis=-1)
    residual[np.arange(count), successors] -= 1
    gradient = h.T @ residual / count
    intercept_gradient = residual.mean(axis=0)
    queries = states[positions]
    losses = []
    for rate in (204.8, 819.2, 3276.8, 13107.2, 52428.8):
        updated = head - (rate / norm) * gradient
        logits = np.stack([queries @ updated, queries @ head - rate * intercept_gradient], axis=1)
        losses.append(-log_softmax(logits, axis=-1)[np.arange(len(targets)), :, targets])
    return norm, np.stack(losses, axis=-1)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("guard", [0, 3, GUARD])
def test_native_signed_updates_match_explicit_sgd_in_mixed_length_batches(scorer, guard):
    tokens, positions, targets = _batch(scorer)
    batch = predict(scorer, tokens, positions, targets, guard=guard)
    np.testing.assert_array_equal(batch.logps, scorer.score(tokens, positions, targets))
    np.testing.assert_array_equal(batch.delta_bits[positions == 0], 0)
    empty = positions[:, 0] <= guard
    np.testing.assert_array_equal(batch.delta_bits[empty], 0)
    np.testing.assert_array_equal(batch.mean_squared_norm[empty], 0)
    indices = np.broadcast_to(np.arange(tokens.shape[1], dtype=np.int32), tokens.shape)
    with jax.set_mesh(scorer.mesh):
        hidden = target_states(
            scorer.model, jax.device_put(tokens, scorer.sharding), jax.device_put(indices, scorer.sharding)
        )
    # The reference indexes individual rows across all local CPU shards.
    states, head = jax.device_get((hidden, scorer.model.output_proj))
    for row in np.flatnonzero(~empty):
        n = np.count_nonzero(positions[row])
        count = positions[row, 0] - guard
        norm, expected = _explicit_sgd(
            states[row], head, tokens[row, 1 : count + 1], positions[row, :n], targets[row, :n]
        )
        assert batch.count[row] == count
        assert batch.mean_squared_norm[row] == pytest.approx(norm, rel=1e-6)
        actual = np.log(2) * batch.delta_bits[row, :n] - batch.logps[row, :n, None, None]
        # Three to nine prompt pairs can give thousands of nats at the largest rate.
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.timeout(180)
def test_teacher_forced_suffix_and_other_documents_cannot_change_the_update(scorer):
    tokens, positions, targets = _batch(scorer)
    base = predict(scorer, tokens, positions, targets, guard=0)
    for i in range(3):
        altered = tokens.copy()
        altered[0, positions[0, i] + 1 :] = (altered[0, positions[0, i] + 1 :] + 7) % 64
        second = predict(scorer, altered, positions, targets, guard=0)
        np.testing.assert_array_equal(second.mean_squared_norm, base.mean_squared_norm)
        np.testing.assert_array_equal(second.logps[0, : i + 1], base.logps[0, : i + 1])
        np.testing.assert_array_equal(second.delta_bits[0, : i + 1], base.delta_bits[0, : i + 1])
        np.testing.assert_array_equal(second.delta_bits[1:], base.delta_bits[1:])


def test_last_eligible_successor_and_signed_inner_products_across_projection_tiles():
    rng = np.random.default_rng(349)
    width = 270
    states = rng.normal(size=(width, 8)).astype(np.float32)
    head = rng.normal(size=(8, 11)).astype(np.float32) * 0.3
    tokens = rng.integers(0, 11, size=width, dtype=np.int32)
    # A negative match in the short final tile must contribute with its sign.
    positions = np.array([260, 261], dtype=np.int32)
    states[256] = -states[positions[0]]
    targets = np.array([tokens[257], tokens[221]], dtype=np.int32)
    score = jax.jit(_losses_shard)

    def run(ids):
        losses, norm = score(states[None], ids[None], positions[None], targets[None], head, 3)
        expected_norm, expected = _explicit_sgd(states, head, ids[1:258], positions, targets)
        assert float(norm[0]) == pytest.approx(expected_norm, rel=1e-6)
        np.testing.assert_allclose(losses[0], expected, atol=2e-5, rtol=2e-5)
        return np.asarray(losses[0])

    base = run(tokens)
    tokens[258:] = (tokens[258:] + 5) % 11
    np.testing.assert_array_equal(run(tokens), base)
    tokens[257] = (tokens[257] + 1) % 11
    assert not np.array_equal(run(tokens), base)


def test_single_pair_extreme_rates_keep_every_label_probability_normalized():
    # Score the entire vocabulary at an antiparallel query. A +52,428.8 match
    # would overflow exp directly, and the two arms move in opposite directions.
    states = jnp.array([[[1.0, 0.0], [-1.0, 0.0]]])
    tokens = jnp.array([[0, 2]])
    positions = jnp.ones((1, 4), dtype=jnp.int32)
    labels = jnp.arange(4)[None, :]
    losses, _ = jax.jit(_losses_shard)(states, tokens, positions, labels, jnp.zeros((2, 4)), 0)
    losses = np.asarray(losses[0])
    assert np.isfinite(losses).all()
    assert losses[2, 0, -1] > 50_000
    assert losses[2, 1, -1] == 0.0
    np.testing.assert_allclose(np.exp(-losses).sum(axis=0), 1.0, atol=1e-6)
