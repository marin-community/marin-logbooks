# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.sharding import compact_grug_mesh

from experiments.grug.moe_hero_ep.model import Transformer

from .continuous_cache import _cache_shard, _probabilities, cache_scores
from .native import BATCH_AXES, COMPUTE_POLICY, NativeScorer, target_states
from .test_native import small_model


class TinyScorer(NativeScorer):
    """Run the real native scoring path on generated weights without loading a GPU checkpoint."""

    def __init__(self):
        self.mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
        self.sharding = NamedSharding(self.mesh, P(BATCH_AXES, None))
        with jax.set_mesh(self.mesh):
            self.model = COMPUTE_POLICY.cast_to_compute(Transformer.init(small_model(), key=jax.random.key(772)))
        self.query_params = None


@pytest.fixture(scope="module")
def scorer():
    return TinyScorer()


@pytest.mark.timeout(180)
def test_all_targets_match_dense_reference_across_query_tiles(scorer):
    vocab = scorer.model.config.vocab_size
    batch = scorer.mesh.size
    tokens = np.array([[9, 3, 5, 3, 6, 2, 3, 4, 8, 3, 2, 4, 5, 1, 4, 1]], dtype=np.int32)
    tokens = (tokens + np.arange(batch, dtype=np.int32)[:, None]) % vocab
    # Score every candidate token at the same position, plus one repeated query
    # in an incomplete final tile. Different devices see different vocab items.
    predictor = 6
    positions = np.full((batch, vocab + 1), predictor, dtype=np.int32)
    targets = np.tile(np.arange(vocab + 1, dtype=np.int32) % vocab, (batch, 1))
    guards = (2, 0, 6, 5)
    temperatures = (15.0, 0.0, 2.5)
    logps, mass = cache_scores(scorer, tokens, positions, targets, temperatures, guards)
    np.testing.assert_array_equal(logps, scorer.score(tokens, positions, targets))
    np.testing.assert_allclose(mass[:, -1], mass[:, 0], rtol=1e-5, atol=1e-6)
    all_positions = np.tile(np.arange(tokens.shape[1], dtype=np.int32), (batch, 1))
    with jax.set_mesh(scorer.mesh):
        hidden = target_states(
            scorer.model, jax.device_put(tokens, scorer.sharding), jax.device_put(all_positions, scorer.sharding)
        )
    hidden = np.asarray(hidden, dtype=np.float64)
    unit = hidden / np.linalg.norm(hidden, axis=-1, keepdims=True)
    for row in range(batch):
        for g, guard in enumerate(guards):
            stop = predictor - guard
            if stop <= 0:
                assert np.isnan(mass[row, :, g]).all()
                continue
            cosine = unit[row, :stop] @ unit[row, predictor]
            for k, temperature in enumerate(temperatures):
                weights = np.exp(temperature * cosine)
                by_token = np.bincount(tokens[row, 1 : stop + 1], weights=weights, minlength=vocab)
                actual = mass[row, :vocab, g, k]
                np.testing.assert_allclose(actual.sum(), 1, rtol=1e-6)
                np.testing.assert_allclose(actual, by_token / by_token.sum(), rtol=1e-5, atol=1e-6)


@pytest.mark.timeout(180)
def test_future_tokens_and_right_padding_are_invisible_to_each_predictor(scorer):
    # Two rows share their prefix. One ends there and the other has many future
    # occurrences of a candidate token. The third row is entirely padding.
    tokens = np.zeros((3, 16), dtype=np.int32)
    tokens[:2, :7] = [7, 4, 3, 5, 4, 6, 8]
    tokens[1, 7:] = 9
    positions = np.zeros((3, 7), dtype=np.int32)
    positions[:2] = [0, 1, 2, 2, 6, 6, 0]
    targets = np.zeros_like(positions)
    targets[:2] = [7, 4, 4, 5, 8, 9, 0]
    batch = tuple(np.tile(x, (scorer.mesh.size, 1)) for x in (tokens, positions, targets))
    logps, mass = cache_scores(scorer, *batch, temperatures=(0.0, 20.0), guards=(0, 1, 6))
    np.testing.assert_array_equal(logps, scorer.score(*batch))
    np.testing.assert_array_equal(logps[0::3], logps[1::3])
    np.testing.assert_array_equal(mass[0::3], mass[1::3])
    assert np.isnan(mass[2::3]).all()
    assert np.isnan(mass[:, [0, 6]]).all()
    assert np.isnan(mass[:, :, 2]).all()
    assert np.isnan(mass[0, 1, 1]).all()
    np.testing.assert_array_equal(mass[0, 1, 0], [1, 1])
    np.testing.assert_array_equal(mass[0, 2, 1], [1, 1])
    np.testing.assert_array_equal(mass[0, [3, 5], :2], 0)
    np.testing.assert_allclose(mass[0, 4, 0, 0], 1 / 6)
    np.testing.assert_array_equal(mass[0, 4, 1], [0, 0])


def test_actual_16k_guard_boundary_and_large_temperature():
    guard = 16_384
    size = guard + 4
    # The first key is orthogonal to the query. Later keys match its direction
    # but have unequal norms, so this also checks the cosine normalization.
    hidden = np.zeros((1, size, 2), np.float32)
    hidden[:, :, 0] = 1
    hidden[0, :3] = [[0, 3], [2, 0], [4, 0]]
    tokens = np.full((1, size), 4, dtype=np.int32)
    tokens[0, 1] = 2
    partitions = jax.jit(_cache_shard)(
        hidden,
        tokens,
        jnp.arange(guard, size)[None, :],
        jnp.array([[2, 2, 4, 4]]),
        jnp.array([0.0, 1.0, 1000.0]),
        jnp.array([guard]),
    )
    mass = _probabilities(np.asarray(partitions))
    assert np.isnan(mass[0, 0, 0]).all()
    np.testing.assert_allclose(mass[0, 1, 0], [1, 1, 1])
    np.testing.assert_allclose(mass[0, 2, 0], [0.5, np.e / (1 + np.e), 1], rtol=1e-6)
    np.testing.assert_allclose(mass[0, 3, 0], [2 / 3, 2 * np.e / (1 + 2 * np.e), 1], rtol=1e-6)
