# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh

from experiments.grug.moe_hero_ep.model import Transformer

from .fit_adapter import pack_adapter, unpack_adapter
from .native import BATCH_AXES, COMPUTE_POLICY, target_logprobs, with_query_ramp
from .query_adapter import HeadScale, Rank8, adapted_model, init_adapter, train_step
from .testing_native import small_model

FLOOR = 4


@pytest.fixture(scope="module")
def packed():
    # The prefix includes a local and a global block. The last layer is also
    # global because of the final-layer rule. Match d1024's KV head split.
    cfg = dataclasses.replace(
        small_model(),
        num_layers=3,
        local_kv_heads=2,
        global_kv_heads=1,
        log_scaling_n_floor=2,
        log_scaling_alpha=0.113,
        log_scaling_power=1.0,
    )
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    with jax.set_mesh(mesh):
        sharding = NamedSharding(mesh, P(BATCH_AXES, None))
        model = Transformer.init(cfg, key=jax.random.key(813))
        tokens = np.random.default_rng(330).integers(cfg.vocab_size, size=(mesh.size, 16), dtype=np.int32)
        ids = np.tile(np.array([[-1] + [0] * 7 + [1] * 8], dtype=np.int32), (mesh.size, 1))
        weight = np.ones_like(ids, dtype=np.float32)
        weight[:, [5, 6, 12, 14]] = [2, 0, 0.25, 0.5]
        return mesh, model, *(jax.device_put(x, sharding) for x in (tokens, ids, weight))


@eqx.filter_jit
def _logits(model, tokens, segments):
    hidden, _ = model(tokens, AttentionMask.causal().with_segment_ids(segments))
    return jnp.einsum("bsd,dv->bsv", hidden, model.output_proj, out_sharding=P(BATCH_AXES, None, None))


def _weighted_ce(logits, tokens):
    # Only these four predictors have positive weight, more than four visible
    # document tokens and a next token before the boundary.
    positions = np.array([5, 12, 13, 14])
    targets = np.asarray(tokens)[:, positions + 1]
    values = np.asarray(logits, dtype=np.float64)[:, positions]
    nll = np.logaddexp.reduce(values, axis=2) - np.take_along_axis(values, targets[..., None], axis=2)[..., 0]
    return np.average(nll.mean(axis=0), weights=[2, 0.25, 1, 0.5])


@pytest.mark.timeout(180)
@pytest.mark.parametrize("kind", ["rank8", "scale"])
def test_train_matches_frozen_loss_and_changes_only_late_predictions(packed, kind):
    mesh, model, tokens, ids, weights = packed
    with jax.set_mesh(mesh):
        params = init_adapter(model.config, kind=kind, seed=169)
        base = _logits(model, tokens, ids)
        off = _logits(adapted_model(model, params, floor=FLOOR), tokens, ids)
        np.testing.assert_allclose(off, base, rtol=1e-5, atol=1e-5)
        optimizer = optax.adam(1e-3)
        state = optimizer.init(params)

        def update(p, s, w):
            return train_step(model, p, s, optimizer, tokens, ids, w, floor=FLOOR)

        learned, state, metrics = update(params, state, weights)
        assert float(metrics["weight"]) == 3.75 * mesh.size
        assert float(metrics["loss"]) == pytest.approx(_weighted_ce(base, tokens), abs=1e-5)
        assert float(metrics["grad_norm"]) > 0
        changed = _logits(adapted_model(model, learned, floor=FLOOR), tokens, ids)
        protected = [1, 2, 3, 4, 8, 9, 10, 11]
        np.testing.assert_allclose(changed[:, protected], base[:, protected], rtol=1e-5, atol=1e-5)
        assert _weighted_ce(changed, tokens) < _weighted_ce(base, tokens)

        # Adam has nonzero moments by now. A batch with only short targets
        # remains a true no-op, including the step counter and momentum.
        short_weights = jnp.where(jnp.arange(16)[None, :] < FLOOR, weights, 0.0)
        unchanged, same_state, empty = update(learned, state, short_weights)
        assert float(empty["weight"]) == 0
        for a, b in zip(jax.tree.leaves((learned, state)), jax.tree.leaves((unchanged, same_state)), strict=True):
            np.testing.assert_array_equal(a, b)
        # Training differentiates a separate last block. Scoring retains the entire
        # native scan. Check them against each other after a nonzero update too.
        twice, _, second = update(learned, state, weights)
        assert float(second["loss"]) == pytest.approx(_weighted_ce(changed, tokens), abs=1e-5)
        if isinstance(params, Rank8):
            # A zero up-projection suppresses the down-projection gradient on step one only.
            np.testing.assert_array_equal(learned.down, params.down)
            assert np.any(np.asarray(twice.down) != np.asarray(learned.down))


@pytest.mark.timeout(180)
@pytest.mark.parametrize("kind", ["rank8", "scale"])
def test_bfloat16_native_scoring_is_causal_and_matches_zero_adapter(packed, kind):
    mesh, model, tokens, ids, weights = packed
    with jax.set_mesh(mesh):
        base = COMPUTE_POLICY.cast_to_compute(model)
        params = init_adapter(base.config, kind=kind, seed=90)
        sharding = NamedSharding(mesh, P(BATCH_AXES, None))
        positions = np.array([[0, 3, 7, 10, 14]], dtype=np.int32)
        targets = tokens[:, positions[0] + 1]
        indices = jax.device_put(np.tile(positions, (mesh.size, 1)), sharding)
        control = target_logprobs(base, tokens, indices, targets)

        def score(adapter, sequence):
            return target_logprobs(adapted_model(base, adapter, floor=FLOOR), sequence, indices, targets)

        np.testing.assert_array_equal(score(params, tokens), control)
        optimizer = optax.adam(0.02)
        learned, _, metrics = train_step(
            base, params, optimizer.init(params), optimizer, tokens, ids, weights, floor=FLOOR
        )
        assert np.isfinite(metrics["loss"]) and float(metrics["grad_norm"]) > 0
        changed = score(learned, tokens)
        np.testing.assert_array_equal(changed[:, :2], control[:, :2])
        assert np.any(np.asarray(changed[:, 2:]) != np.asarray(control[:, 2:]))
        perturbed = score(learned, tokens.at[:, 8:].set(7))
        np.testing.assert_array_equal(changed[:, :3], perturbed[:, :3])


@pytest.mark.timeout(180)
def test_equal_head_scales_reproduce_native_ramp_when_only_last_layer_is_global(packed):
    mesh, _, tokens, ids, _ = packed
    cfg = dataclasses.replace(small_model(), num_kv_heads=1, local_kv_heads=1, global_kv_heads=1)
    with jax.set_mesh(mesh):
        model = Transformer.init(cfg, key=jax.random.key(919))
        # A two-key floor puts both documents' last predictors at or near saturation.
        native = with_query_ramp(model, depth_ramp=0, uniform_ramp=-0.13, floor=2)
        params = HeadScale(jax.sharding.reshard(jnp.full((cfg.num_heads,), -0.13), P()))
        expected = _logits(native, tokens, ids)
        actual = _logits(adapted_model(model, params, floor=2), tokens, ids)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kind", ["rank8", "scale"])
def test_adapter_round_trip_requires_the_original_weights(kind):
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    with jax.set_mesh(mesh):
        params = init_adapter(small_model(), kind=kind, seed=20)
        params = jax.tree.map(lambda x: x + 0.375, params)
        blob = pack_adapter(params, "parent-a", provenance={"seed": 20})
        restored = unpack_adapter(blob, "parent-a", mesh)
        for original, actual in zip(params, restored, strict=True):
            np.testing.assert_array_equal(original, actual)
        with pytest.raises(ValueError, match="different weights"):
            unpack_adapter(blob, "parent-b", mesh)
