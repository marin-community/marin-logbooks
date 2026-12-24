# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check XSA pullbacks and audit telemetry against dense packed attention."""

from dataclasses import replace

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
from levanter.grug.grug_moe import MOE_DROPPED_ASSIGNMENTS_METRIC
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep import model as grug
from experiments.grug.moe_hero_ep import train as trainer

from .delta_gradient import DeltaGradient, DeltaMode, _MarkedMask
from .testing_native import small_model

WINDOW = 16


def _segments():
    rows = np.zeros((4, 64), np.int32)
    rows[1, :7] = -1
    rows[1, 29:32] = -1  # Same ID reappears across a CP seam after padding.
    rows[2] = np.arange(64) // WINDOW
    rows[3, 15:] = 1
    rows[3, 58:] = -1
    return rows


def _dense(q, k, v, allowed):
    k, v = (jnp.repeat(x, 2, axis=2) for x in (k, v))
    scores = jnp.einsum("bqhd,bkhd->bhqk", q, k) / np.sqrt(q.shape[-1])
    probs = jax.nn.softmax(jnp.where(allowed[:, None], scores, -1e9))
    output = jnp.einsum("bhqk,bkhd->bqhd", probs, v)
    coeff = jnp.sum(output * v, axis=-1, keepdims=True) / (jnp.sum(v**2, axis=-1, keepdims=True) + 1e-6)
    return output - coeff * v


def _reference(docs, q, k, v, grad):
    allowed = np.zeros((*docs.shape, docs.shape[1]), bool)
    recent = np.zeros_like(allowed)
    for b, row in enumerate(docs):
        start = 0
        for i, doc in enumerate(row):
            if i and doc != row[i - 1]:
                start = i
            if doc >= 0:
                allowed[b, i, start : i + 1] = True
                recent[b, i, max(start, i + 1 - WINDOW) : i + 1] = True
    ramp = np.clip(allowed.sum(axis=-1) / WINDOW - 1, 0, 1).astype(np.float32)
    h = grad * ramp[..., None, None]
    full, pull_full = jax.vjp(lambda a, b, c: _dense(a, b, c, allowed), q, k, v)
    _, pull_recent = jax.vjp(lambda a, b, c: _dense(a, b, c, recent), q, k, v)
    base, late, short = pull_full(grad), pull_full(h), pull_recent(h)
    difference = jax.tree.map(jnp.subtract, late, short)
    expected = {
        DeltaMode.AUDIT: base,
        DeltaMode.LATE: jax.tree.map(jnp.add, base, late),
        DeltaMode.DIFFERENTIAL: jax.tree.map(jnp.add, base, difference),
    }
    energies = np.array([sum(np.sum(x**2) for x in xs) for xs in ((grad,), (h,), late, short, difference)])
    return np.asarray(full), jax.device_get(expected), energies


@pytest.mark.multidevice
@pytest.mark.timeout(240)
def test_context_parallel_dense_xsa_value_pullbacks_and_audit():
    docs = _segments()
    rng = np.random.default_rng(87)
    inputs = [rng.normal(size=(*docs.shape, heads, 8)).astype(np.float32) for heads in (4, 2, 2, 4)]
    inputs[-1][docs < 0] = 0
    reference, expected, energies = _reference(docs, *inputs)
    config = small_model()

    def compute(q, k, v, upstream, segments, selected, probe):
        mask = AttentionMask.causal().with_segment_ids(segments)
        bounds = fa4_cute_segment_bounds(mask, batch_size=docs.shape[0], seq_len=docs.shape[1], sliding_window=None)
        marked = _MarkedMask(
            is_causal=True,
            segment_ids=mask.segment_ids,
            fa4_bounds=jax.tree.map(lambda x: reshard(x, P(grug._BATCH_AXES, "context")), bounds),
            selected=selected,
            probe=probe,
        )
        out = grug._exclusive_attention(config, "context", q, k, v, marked)
        return jnp.sum(out * upstream), out

    with use_cpu_devices(8), jax.set_mesh(mesh := compact_grug_mesh(context_axis_size=8)):
        layout = NamedSharding(mesh, P(grug._BATCH_AXES, "context", None, None))
        arrays = [jax.device_put(x, layout) for x in inputs]
        segments = jax.device_put(docs, NamedSharding(mesh, P(grug._BATCH_AXES)))
        probe = reshard(jnp.zeros(5, jnp.float32), P())
        baseline = jax.jit(jax.value_and_grad(compute, argnums=(0, 1, 2), has_aux=True))
        (_, native_output), _ = jax.device_get(baseline(*arrays, segments, True, probe))
        for mode in DeltaMode:
            with DeltaGradient(mode, WINDOW).patch():
                run = jax.jit(jax.value_and_grad(compute, argnums=(0, 1, 2, 6), has_aux=True))
                # Toggle the traced switch in the same executable for a bitwise
                # comparison. Separately compiled FP32 VJPs can fuse differently.
                _, (*inactive, _) = jax.device_get(run(*arrays, segments, False, probe))
                for selected in (True, False):
                    (_, output), (*actual, stats) = jax.device_get(run(*arrays, segments, selected, probe))
                    np.testing.assert_array_equal(output, native_output)
                    np.testing.assert_allclose(output[docs >= 0], reference[docs >= 0], rtol=5e-6, atol=1e-6)
                    target = expected[mode if selected else DeltaMode.AUDIT]
                    for dx, ref, unchanged in zip(actual, target, inactive, strict=True):
                        np.testing.assert_allclose(dx, ref, rtol=1e-5, atol=2e-6)
                        # Row 2 comprises four complete short documents.
                        if selected:
                            np.testing.assert_array_equal(dx[2], unchanged[2], err_msg=mode)
                            if mode == DeltaMode.AUDIT:
                                np.testing.assert_array_equal(dx, unchanged)
                    if mode == DeltaMode.AUDIT:
                        np.testing.assert_allclose(stats, energies if selected else 0, rtol=3e-6)


def _config():
    return replace(
        small_model(),
        num_layers=3,
        num_experts=8,
        max_seq_len=64,
        moe_implementation="fixed_all_to_all",
        capacity_factor=4.0,
        report_capacity_overflow=True,
        log_scaling_n_floor=8,
        log_scaling_alpha=0.2,
        log_scaling_power=1.0,
        global_kv_heads=1,
        local_kv_heads=2,
    )


def _batch(mesh, short=False):
    segments = _segments()
    if short:
        segments[:] = np.arange(64) // WINDOW
    ids = np.random.default_rng(31).integers(0, 64, size=segments.shape, dtype=np.int32)
    mass = (segments >= 0).astype(np.float32)
    mass[:, :-1] *= segments[:, :-1] == segments[:, 1:]
    mass[:, -1] = 0
    layout = NamedSharding(mesh, P(grug._BATCH_AXES, None))
    tokens, weights, docs = (jax.device_put(x, layout) for x in (ids, mass, segments))
    return GrugLmExample(tokens, weights, AttentionMask.causal().with_segment_ids(docs))


@pytest.mark.timeout(300)
def test_native_forward_router_and_unmodified_short_or_audit_updates():
    # Match the training policy. The FP32 attention-level test above separately
    # checks exact short-row cotangents before propagation into earlier blocks.
    policy = jmp.get_policy("params=bfloat16,compute=bfloat16,output=bfloat16")
    with use_cpu_devices(1), jax.set_mesh(mesh := compact_grug_mesh()):
        model = policy.cast_to_param(grug.Transformer.init(_config(), key=jax.random.key(537)))
        long, short = _batch(mesh), _batch(mesh, short=True)

        def run(rule):
            return jax.jit(lambda model, batch: trainer._loss_and_grads(model, batch, policy, 1e-4, rule))

        native = run(None)
        (loss, metrics), base = native(model, long)
        (short_loss, _), short_base = native(model, short)
        for mode in DeltaMode:
            rule = DeltaGradient(mode, WINDOW)
            with rule.patch():
                compute = run(rule)
                (value, stats), grad = compute(model, long)
                (early, _), early_grad = compute(model, short)
                np.testing.assert_array_equal(early, short_loss)
                jax.tree.map(np.testing.assert_array_equal, early_grad, short_base)
                np.testing.assert_array_equal(value, loss)
                assert stats["train/aux_loss"] == 0
                assert stats["train/aux/delta_max_drops"] == np.max(metrics[MOE_DROPPED_ASSIGNMENTS_METRIC])
                if mode == DeltaMode.AUDIT:
                    jax.tree.map(np.testing.assert_array_equal, grad, base)
                    assert 0 < stats["train/aux/delta_differential_norm"] < np.inf
                else:
                    changed = grad.stacked_blocks.stacked.attn.w_q - base.stacked_blocks.stacked.attn.w_q
                    assert np.linalg.norm(changed[-1]) > 0
        np.testing.assert_array_equal(run(None)(model, long)[0][0], loss)


@pytest.mark.multidevice
@pytest.mark.timeout(300)
@pytest.mark.parametrize("mode", (DeltaMode.AUDIT, DeltaMode.DIFFERENTIAL))
def test_context_parallel_optimizer_step_with_pinned_masters(mode):
    optimizer = optax.adam(0.001)
    policy = jmp.get_policy("params=bfloat16,compute=bfloat16,output=bfloat16")
    master = trainer.MasterParamMode.FP32_PINNED_HOST
    rule = DeltaGradient(mode, WINDOW)
    with use_cpu_devices(8), jax.set_mesh(mesh := compact_grug_mesh(context_axis_size=8)), rule.patch():
        batch = _batch(mesh)

        def initialize(key):
            return trainer.initial_state(
                _config(),
                optimizer=optimizer,
                mp=policy,
                key=key,
                ema_beta=None,
                offload_opt_state=True,
                master_param_mode=master,
            )

        state = jax.jit(initialize)(jax.random.key(51))
        schema = jax.tree.structure(state.params)
        step = trainer._make_train_step(
            optimizer,
            policy,
            z_loss_weight=1e-4,
            ema_beta=None,
            offload_opt_state=True,
            master_param_mode=master,
            auxiliary_loss=rule,
        )
        for _ in range(2):
            state, stats, _ = step(state, batch)
            assert jax.tree.structure(state.params) == schema
            assert state.master_params.output_proj.sharding.memory_kind == "pinned_host"
            assert np.isfinite(stats["train/loss"])
            if mode == DeltaMode.AUDIT:
                assert 0 < stats["train/aux/delta_differential_norm"] < np.inf
