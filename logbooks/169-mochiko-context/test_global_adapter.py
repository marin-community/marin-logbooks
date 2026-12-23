# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import io
import json
from dataclasses import replace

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

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer

from .fit_global import model_identity, pack_adapter, smoke, unpack_adapter
from .global_adapter import adapted_model, apply_gain, init_gains, train_step
from .interpolate import Endpoint
from .native import BATCH_AXES, COMPUTE_POLICY, target_logprobs

FLOOR = 4


@pytest.fixture(scope="module")
def packed():
    # Both a scheduled global layer and a final partial group, with SConv and GQA.
    cfg = GrugModelConfig(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_experts=4,
        num_experts_per_token=2,
        latent_dim=16,
        num_layers=3,
        num_heads=4,
        num_kv_heads=2,
        local_kv_heads=2,
        global_kv_heads=1,
        head_dim=8,
        max_seq_len=16,
        sliding_window=8,
        global_every=2,
        initializer_std=0.1,
        qk_mult=1.48,
        log_scaling_n_floor=4,
        log_scaling_alpha=0.2,
        log_scaling_power=1.0,
        attention_implementation="reference",
        moe_implementation="scatter",
        sconv=True,
        rope_fused=True,
    )
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    with jax.set_mesh(mesh):
        model = Transformer.init(cfg, key=jax.random.key(813))
        layout = NamedSharding(mesh, P(BATCH_AXES, None))
        tokens = np.random.default_rng(902).integers(cfg.vocab_size, size=(mesh.size, 16), dtype=np.int32)
        segments = np.tile(np.array([[-1] + [0] * 7 + [1] * 7 + [-1]], dtype=np.int32), (mesh.size, 1))
        weights = np.ones(tokens.shape, dtype=np.float32)
        weights[:, [5, 6, 12, 13]] = [2, 0, 0.5, 0.25]
        return mesh, model, *(jax.device_put(x, layout) for x in (tokens, segments, weights))


@eqx.filter_jit
def _logits(model, tokens, segments):
    return model.logits(tokens, mask=AttentionMask.causal().with_segment_ids(segments))


def test_ramp_applies_after_the_projection_only_for_long_global_queries():
    keys = jnp.array([[1, 16384, 32768, 65536, 131072]])
    output = jnp.broadcast_to(jnp.array([4.0, -2.0], dtype=jnp.bfloat16), (1, 5, 2))
    gains = jnp.array([0.5, -0.5])
    global_output = apply_gain(output, gains, keys, True, 16384)
    np.testing.assert_array_equal(global_output[0], [[4, -2], [4, -2], [5, -1.5], [6, -1], [6, -1]])
    np.testing.assert_array_equal(apply_gain(output, gains, keys, False, 16384), output)


@pytest.mark.timeout(180)
def test_weighted_step_matches_dense_ce_and_empty_batch_preserves_moments(packed):
    mesh, model, tokens, segments, weights = packed
    with jax.set_mesh(mesh):
        gains = init_gains(model.config)
        optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.003))
        baseline = np.asarray(_logits(model, tokens, segments), dtype=np.float64)
        # Predictor 6 is masked, 7 crosses documents, 14 predicts padding.
        positions = np.array([5, 12, 13])
        labels = np.asarray(tokens)[:, positions + 1, None]
        logits = baseline[:, positions]
        nll = np.logaddexp.reduce(logits, axis=-1) - np.take_along_axis(logits, labels, axis=-1)[..., 0]
        expected = np.average(nll.mean(axis=0), weights=[2, 0.5, 0.25])
        learned, state, metrics = train_step(
            model, gains, optimizer.init(gains), optimizer, tokens, segments, weights, floor=FLOOR
        )
        assert float(metrics["weight"]) == 2.75 * mesh.size
        assert float(metrics["loss"]) == pytest.approx(expected, abs=1e-5)
        assert np.isfinite(metrics["grad_norm"]) and float(metrics["grad_norm"]) > 0
        assert np.all(np.linalg.norm(np.asarray(learned), axis=1) > 0)
        # Preserve Adam's step and nonzero moments when only boundary/padding labels remain.
        masked = weights.at[:, positions].set(0)
        same, next_state, empty = train_step(model, learned, state, optimizer, tokens, segments, masked, floor=FLOOR)
        assert float(empty["weight"]) == 0
        for a, b in zip(jax.tree.leaves((learned, state)), jax.tree.leaves((same, next_state)), strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.timeout(180)
def test_bf16_parity_causality_and_document_resets_after_an_update(packed):
    mesh, model, tokens, segments, weights = packed
    with jax.set_mesh(mesh):
        base = COMPUTE_POLICY.cast_to_compute(model)
        gains = init_gains(base.config)
        before = _logits(base, tokens, segments)
        off = adapted_model(base, gains, floor=FLOOR)
        np.testing.assert_array_equal(_logits(off, tokens, segments), before)
        optimizer = optax.adam(0.01)
        learned, _, metrics = train_step(
            base, gains, optimizer.init(gains), optimizer, tokens, segments, weights, floor=FLOOR
        )
        assert np.isfinite(metrics["loss"])
        tuned = adapted_model(base, learned, floor=FLOOR)
        after = _logits(tuned, tokens, segments)
        protected = [1, 2, 3, 4, 8, 9, 10, 11]
        np.testing.assert_array_equal(after[:, protected], before[:, protected])
        assert np.any(np.asarray(after[:, [5, 6, 7, 12, 13, 14]]) != np.asarray(before[:, [5, 6, 7, 12, 13, 14]]))
        future = _logits(tuned, tokens.at[:, 13:].set(3), segments)
        np.testing.assert_array_equal(after[:, :13], future[:, :13])
        other = _logits(tuned, tokens.at[:, :8].set(3), segments)
        np.testing.assert_array_equal(after[:, 8:15], other[:, 8:15])
        indices = jax.device_put(np.tile(np.array([[1, 3, 8, 14]], np.int32), (mesh.size, 1)), tokens.sharding)
        labels = tokens[:, [2, 4, 9, 15]]
        native = target_logprobs(base, tokens, indices, labels)
        np.testing.assert_array_equal(target_logprobs(off, tokens, indices, labels), native)
        changed = target_logprobs(tuned, tokens, indices, labels)
        np.testing.assert_array_equal(changed[:, :2], native[:, :2])
        short, ids = tokens[:, :FLOOR], segments[:, :FLOOR]
        np.testing.assert_array_equal(_logits(tuned, short, ids), _logits(base, short, ids))
        check = smoke(base, learned, tokens, floor=FLOOR)
        assert check["long_changed"] > 0


def test_adapter_round_trip_binds_loaded_checkpoint_attention_rows_and_gains(packed):
    mesh, model, *_ = packed
    cfg = replace(model.config, log_scaling_n_floor=16_384)
    endpoint = Endpoint("test/checkpoints/step-1234", "first", "master_params")
    identity = model_identity(endpoint, "tiny", cfg)
    with jax.set_mesh(mesh):
        gains = init_gains(cfg) + 0.125
        blob = pack_adapter(gains, identity, step=32, rate=0.003)
        restored, recipe = unpack_adapter(blob, identity, mesh)
        np.testing.assert_array_equal(gains, restored)
        assert (recipe["step"], recipe["rate"]) == (32, 0.003)
        for changed in (replace(endpoint, metadata_digest="second"), replace(endpoint, path="different")):
            with pytest.raises(ValueError, match="binding"):
                unpack_adapter(blob, model_identity(changed, "tiny", cfg), mesh)
        with pytest.raises(ValueError, match="attention"):
            model_identity(endpoint, "tiny", replace(cfg, log_scaling_alpha=0.113))
        with np.load(io.BytesIO(blob), allow_pickle=False) as data:
            original = json.loads(data["metadata"].item())
        for field in ("rows_sha256", "gains"):
            meta = json.loads(json.dumps(original))
            values = np.asarray(gains).copy()
            if field == "rows_sha256":
                meta["recipe"][field] = "different"
            else:
                values[0, 5] += 1.0
            buffer = io.BytesIO()
            np.savez(buffer, gains=values, metadata=json.dumps(meta))
            with pytest.raises(ValueError, match=r"recipe mismatch|Invalid global gains"):
                unpack_adapter(buffer.getvalue(), identity, mesh)
