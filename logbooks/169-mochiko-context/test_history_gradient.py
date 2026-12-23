# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import draccus
import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
import pytest
from jax.sharding import NamedSharding, reshard
from jax.sharding import PartitionSpec as P
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask, fa4_cute_segment_bounds
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices
from marin.execution.fingerprint import canonical_json
from marin.execution.lazy import StepContext

from experiments.grug.moe_hero_ep import train as grug
from experiments.grug.moe_hero_ep.model import CausalSelfAttention, HistoryDirection, HistoryGradient

from . import train
from .native import BATCH_AXES
from .testing_native import small_model


def test_control_preserves_increment_norm_and_rotates_only_the_update():
    # The first active head has history difference (1, 0, 0, 0), the second has none.
    visible = jnp.array([[1, 4608, 4609, 65536]])
    full = jnp.broadcast_to(jnp.array([2.0, 0, 0, 0]), (1, 4, 2, 4))
    recent = full.at[:, :, 0, 0].set(1)
    g = jnp.broadcast_to(jnp.array([3.0, -1, 4, 2]), full.shape)
    g = g.at[:, -1].set(-g[:, -1])
    delta = 6 / 1.05
    aligned = HistoryGradient(HistoryDirection.ALIGNED).adjust(g, full, recent, visible)
    placebo = HistoryGradient(HistoryDirection.ROTATED).adjust(g, full, recent, visible)
    for actual, channel in [(aligned, 0), (placebo, 2)]:
        expected = g.at[0, 2:, 0, channel].add(jnp.array([delta, -delta]))
        np.testing.assert_allclose(actual, expected, rtol=1e-6)
    np.testing.assert_allclose(jnp.linalg.norm(aligned - g), jnp.linalg.norm(placebo - g), rtol=1e-6)


def test_history_gradient_resumes_only_its_own_pilot():
    def build(rule, *, resume=False):
        step = train.pilot(
            "d768",
            phase="65k",
            updates=1024 if resume else 768,
            at_update=(8, 32, 64, 128, 256, 384, 512),
            continue_after=(768,) if resume else (),
            mix=train.LongMix(16.0),
            direct_from_4k=True,
            attention=train.Attention.GROWING,
            history_gradient=rule,
            version="2026.12.23",
            wandb_mode="offline",
        )
        ctx = StepContext.for_fingerprint(step.runtime_args.keys(), step.deps)
        return step.name, step.build_config(ctx)

    original, control = build(None)
    assert original.endswith("cg169-d768-65k-x16-768-direct4k-growing-f72c2318")
    assert "history_gradient" not in canonical_json(control.model)
    names = {original}
    for direction in HistoryDirection:
        rule = HistoryGradient(direction)
        name, run = build(rule)
        _, resumed = build(rule, resume=True)
        assert name not in names
        names.add(name)
        assert resumed.trainer.trainer.load_checkpoint_path[-1] == f"{name}@2026.12.23/checkpoints/step-{run.stop_step}"
        assert run.data == control.data and run.optimizer == control.optimizer
        assert run.model == resumed.model == dataclasses.replace(control.model, history_gradient=rule)
        assert draccus.encode(run.model)["history_gradient"]["direction"] == direction.value


@jax.jit
def _backprop(layer, inputs, mask, global_layer, scale, grad):
    def forward(attn, x):
        return attn(x, mask, disable_rope=global_layer, is_global=global_layer, global_query_scale=scale)

    y, pullback = jax.vjp(forward, layer, inputs)
    return y, pullback(grad)


@pytest.mark.timeout(120)
def test_qkv_and_input_gradients_match_full_attention_with_an_independent_recent_window():
    cfg = dataclasses.replace(small_model(), local_kv_heads=2, global_kv_heads=1, sconv=False)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    with jax.set_mesh(mesh):
        spec = P(BATCH_AXES, None)
        rows = np.tile([[-1] + [0] * 8 + [1] * 5 + [-1] * 2], (mesh.size, 1))
        counts = np.tile([[1, *range(1, 9), *range(1, 6), 1, 1]], (mesh.size, 1))
        visible = reshard(jnp.array(counts), spec)
        docs = AttentionMask.causal().with_segment_ids(reshard(jnp.array(rows), spec))
        bounds = fa4_cute_segment_bounds(docs, batch_size=mesh.size, seq_len=rows.shape[1], sliding_window=None)
        mask = docs.with_fa4_bounds(*(reshard(v, spec) for v in bounds))
        scale = 1 + 0.2 * jnp.log(jnp.maximum(visible / 6, 1))
        shape = (*rows.shape, cfg.hidden_dim)
        x, incoming = (reshard(jax.random.normal(jax.random.key(s), shape), spec) for s in (14, 28))
        layer = CausalSelfAttention.init(cfg, key=jax.random.key(11))
        # With a unit gate and identity output map, each head's XSA output is directly observable.
        layer = eqx.tree_at(lambda m: m.w_o, layer, jax.device_put(jnp.eye(cfg.hidden_dim), layer.w_o.sharding))
        full, (plain, _) = _backprop(layer, x, mask, True, scale, incoming)
        recent = layer(x, docs.with_sliding_window(3), disable_rope=True, is_global=True, global_query_scale=scale)
        heads = (*rows.shape, cfg.num_heads, cfg.inferred_head_dim)
        for direction in HistoryDirection:
            rule = HistoryGradient(direction, window=3, floor=4)
            modified = dataclasses.replace(layer, cfg=dataclasses.replace(cfg, history_gradient=rule))
            actual, (weights, dx) = _backprop(modified, x, mask, True, scale, incoming)
            np.testing.assert_array_equal(actual, full)
            cotangent = rule.adjust(incoming.reshape(heads), full.reshape(heads), recent.reshape(heads), visible)
            _, (reference, dx_reference) = _backprop(layer, x, mask, True, scale, cotangent.reshape(shape))
            np.testing.assert_allclose(dx, dx_reference, rtol=2e-5, atol=2e-6)
            for name in ("w_q", "w_k", "w_v"):
                np.testing.assert_allclose(getattr(weights, name), getattr(reference, name), rtol=2e-5, atol=2e-6)
            assert np.max(np.abs(weights.w_q - plain.w_q)) > 1e-4
            np.testing.assert_array_equal(weights.w_o, plain.w_o)
            np.testing.assert_array_equal(weights.attn_gate, plain.attn_gate)
            # Even a local layer above the floor uses ordinary gradients. Keep reductions in the
            # same order for bitwise comparison since XLA fuses across the identity differently.
            with jax.disable_jit():
                _, (_, local) = _backprop(layer, x, mask, False, scale, incoming)
                _, (_, local_actual) = _backprop(modified, x, mask, False, scale, incoming)
            np.testing.assert_array_equal(local_actual, local)


@pytest.mark.multidevice
@pytest.mark.timeout(240)
def test_bf16_expert_parallel_update_keeps_the_forward_and_changes_global_queries():
    config = dataclasses.replace(
        small_model(),
        local_kv_heads=2,
        global_kv_heads=1,
        moe_implementation="fixed_all_to_all",
        capacity_factor=4.0,
        report_capacity_overflow=True,
        log_scaling_n_floor=6,
        log_scaling_alpha=0.2,
        log_scaling_power=1.0,
    )
    mp = jmp.get_policy("p=f32,c=bf16")
    optimizer = optax.sgd(learning_rate=0.01)
    with use_cpu_devices(4), jax.set_mesh(mesh := compact_grug_mesh(expert_axis_size=4, replica_axis_size=1)):
        layout = NamedSharding(mesh, P(BATCH_AXES, None))
        ids = np.random.default_rng(107).integers(config.vocab_size, size=(8, 16), dtype=np.int32)
        weights = np.ones_like(ids, dtype=np.float32)
        weights[:, -1] = 0
        segments = np.zeros_like(ids)
        segments[::2, 12:] = 1
        segments[1::2, 5:] = 1
        step = grug._make_train_step(optimizer, mp, z_loss_weight=1e-4, ema_beta=None)

        def update(rule):
            cfg = dataclasses.replace(config, history_gradient=rule)
            state = grug.initial_state(cfg, optimizer=optimizer, mp=mp, key=jax.random.key(181), ema_beta=None)
            tokens, loss_weight, docs = (jax.device_put(x, layout) for x in (ids, weights, segments))
            batch = GrugLmExample(tokens, loss_weight, AttentionMask.causal().with_segment_ids(docs))
            state, metrics, _ = step(state, batch)
            return metrics["train/loss"], state.pending_qb_betas, state.params.stacked_blocks.stacked.attn.w_q

        loss, betas, queries = update(None)
        for direction in HistoryDirection:
            actual, routing, changed = update(HistoryGradient(direction, window=3, floor=4))
            np.testing.assert_array_equal(actual, loss)
            np.testing.assert_array_equal(routing, betas)
            assert np.isfinite(changed).all()
            assert np.max(np.abs(changed[-1] - queries[-1])) > 1e-7
