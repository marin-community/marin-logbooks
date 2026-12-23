# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.checkpoint import save_checkpoint
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer, apply_qb_betas

from .measure import parse_args
from .native import (
    BATCH_AXES,
    COMPUTE_POLICY,
    _restore,
    inference_attention,
    scaled_logprobs,
    target_logprobs,
    target_states,
    with_query_ramp,
)


def small_model() -> GrugModelConfig:
    return GrugModelConfig(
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
        rope_fused=True,
        sconv=True,
    )


def test_target_logprobs_match_full_causal_logits():
    config = small_model()
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    rng = np.random.default_rng(599)
    batch = mesh.size * 2
    tokens = rng.integers(config.vocab_size, size=(batch, 16), dtype=np.int32)
    positions = np.tile(np.array([[2, 9, 14], [12, 0, 4]], dtype=np.int32), (mesh.size, 1))
    rows = np.arange(batch)[:, None]
    targets = tokens[rows, positions + 1]
    with jax.set_mesh(mesh):
        model = Transformer.init(config, key=jax.random.key(21))
        sharding = NamedSharding(mesh, P(BATCH_AXES, None))
        inputs = [jax.device_put(x, sharding) for x in (tokens, positions, targets)]
        scores = np.asarray(target_logprobs(model, *inputs))
        logits = jax.jit(Transformer.logits)(model, inputs[0])
        expected = np.asarray(jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1))[rows, positions, targets]
    np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-5)


def test_normalized_logit_difference_matches_dense_distributions():
    config = small_model()
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    rng = np.random.default_rng(971)
    batch = mesh.size
    full = rng.integers(config.vocab_size, size=(batch, 16), dtype=np.int32)
    short = full[:, 8:]
    with jax.set_mesh(mesh):
        model = Transformer.init(config, key=jax.random.key(216))
        layout = NamedSharding(mesh, P(BATCH_AXES, None))
        a, b = [jax.device_put(x, layout) for x in (short, full)]
        positions = jax.device_put(np.tile(np.array([[1, 3, 6]], dtype=np.int32), (batch, 1)), layout)
        targets = jax.device_put(short[:, [2, 4, 7]], layout)
        prefix = target_states(model, a, positions)
        extended = target_states(model, b, positions + 8)
        logits = jax.jit(Transformer.logits)
        left = np.asarray(logits(model, a))[:, [1, 3, 6]].astype(np.float64)
        right = np.asarray(logits(model, b))[:, [9, 11, 14]].astype(np.float64)
        for scale in [0.0, 0.5, 1.0, 1.5]:
            logps = scaled_logprobs(
                prefix, extended, model.output_proj, targets, jax.device_put(np.float32(scale), NamedSharding(mesh, P()))
            )
            dense = left + scale * (right - left)
            normalized = dense - np.logaddexp.reduce(dense, axis=2, keepdims=True)
            expected = np.take_along_axis(normalized, np.asarray(targets)[..., None], axis=2)[..., 0]
            np.testing.assert_allclose(logps, expected, rtol=1e-5, atol=1e-5)


def test_log_scaling_preserves_right_padded_controls_through_the_final_target():
    args = parse_args("--corpus data --out scores --stage ctx4k --size d512 --log-scale 8 0.5 2".split())
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    rng = np.random.default_rng(170)
    config = small_model()
    # Row 0's three targets see 6, 7 and 8 keys. Row 1 shares the same padded width but crosses the floor.
    tokens = rng.integers(config.vocab_size, size=(2, 16), dtype=np.int32)
    positions = np.array([[5, 6, 7], [7, 8, 14]], dtype=np.int32)
    targets = tokens[np.arange(2)[:, None], positions + 1]
    tokens[0, 8:] = 0
    tokens[1, 15:] = 0
    with jax.set_mesh(mesh):
        sharding = NamedSharding(mesh, P(BATCH_AXES, None))
        inputs = [jax.device_put(np.tile(x, (mesh.size, 1)), sharding) for x in (tokens, positions, targets)]

        def scores(cfg):
            model = COMPUTE_POLICY.cast_to_compute(Transformer.init(cfg, key=jax.random.key(18)))
            return np.asarray(target_logprobs(model, *inputs))

        base = scores(config)
        scaled = scores(inference_attention(config, log_scale=args.log_scale))
    np.testing.assert_allclose(scaled[0], base[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(scaled[1, 0], base[1, 0], rtol=1e-5, atol=1e-5)
    assert abs(scaled[1, -1] - base[1, -1]) > 1e-4


def test_query_ramps_preserve_packed_controls_and_change_long_predictions():
    args = parse_args("--corpus data --out scores --stage ctx65k --size d768 --depth-ramp .08 --uniform-ramp 0".split())
    cfg = dataclasses.replace(
        small_model(), num_layers=3, log_scaling_n_floor=2, log_scaling_alpha=0.113, log_scaling_power=1.0
    )
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    with jax.set_mesh(mesh):
        layout = NamedSharding(mesh, P(BATCH_AXES, None))
        ids = np.random.default_rng(169).integers(cfg.vocab_size, size=(mesh.size, 16), dtype=np.int32)
        tokens = jax.device_put(ids, layout)
        segments = np.tile(np.array([[-1] + [0] * 7 + [1] * 8], dtype=np.int32), (mesh.size, 1))
        mask = AttentionMask.causal().with_segment_ids(jax.device_put(segments, layout))
        model = Transformer.init(cfg, key=jax.random.key(771))
        logits = jax.jit(Transformer.logits)
        control = np.asarray(logits(model, tokens, mask))

        def score(depth, uniform):
            changed = with_query_ramp(model, depth_ramp=depth, uniform_ramp=uniform, floor=4)
            return np.asarray(logits(changed, tokens, mask))

        np.testing.assert_array_equal(score(0, 0), control)
        tilted = score(args.depth_ramp, args.uniform_ramp)
        uniform = score(0, 0.08)
    # The count includes the query, starts over in document 1, and excludes left padding.
    protected = [1, 2, 3, 4, 8, 9, 10, 11]
    for changed in (tilted, uniform):
        np.testing.assert_allclose(changed[:, protected], control[:, protected], rtol=1e-5, atol=1e-5)
        assert np.max(np.abs(changed[:, -1] - control[:, -1])) > 1e-4
    # Both arms sharpen the last layer equally. They have opposite effects at the first global layer.
    assert np.max(np.abs(tilted[:, -1] - uniform[:, -1])) > 1e-4


@pytest.mark.multidevice
@pytest.mark.timeout(180)
def test_restore_keeps_experts_sharded_and_preserves_predictions(tmp_path):
    checkpoint = str(tmp_path / "checkpoint")
    config = small_model()
    with use_cpu_devices(4):
        with jax.set_mesh(compact_grug_mesh(expert_axis_size=4, replica_axis_size=1)):
            model = Transformer.init(config, key=jax.random.key(22))
            pending = jnp.array([[2.0, 4, 1, -3], [1.0, -1, -2, 3]])
            state = {
                "master_params": model,
                "params": jax.tree.map(lambda x: jnp.zeros_like(x, dtype=jnp.bfloat16), model),
                "pending_qb_betas": pending,
            }
            save_checkpoint(state, step=1, checkpoint_path=checkpoint, is_temporary=False)
            reference = jax.tree.map(np.asarray, COMPUTE_POLICY.cast_to_compute(apply_qb_betas(model, pending)))
        restored, mesh = _restore(checkpoint, config, expert_shards=4)
        with jax.set_mesh(mesh):
            bank = restored.stacked_blocks.stacked.mlp.expert_mlp
            for weight in (bank.w_gate, bank.w_up, bank.w_down):
                assert sum(shard.data.nbytes for shard in weight.addressable_shards) == weight.nbytes
            sharding = NamedSharding(mesh, P(BATCH_AXES, None))
            ids = np.random.default_rng(14).integers(config.vocab_size, size=(4, 16), dtype=np.int32)
            inputs = [jax.device_put(value, sharding) for value in (ids, np.zeros((4, 1), dtype=np.int32), ids[:, 1:2])]
            scores = target_logprobs(restored, *inputs)
            expected = target_logprobs(jax.tree.map(jnp.asarray, reference), *inputs)
            np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-5)
