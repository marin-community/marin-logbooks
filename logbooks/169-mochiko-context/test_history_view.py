# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask, fa4_cute_segment_bounds
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep import model as grug
from experiments.grug.moe_hero_ep import train as trainer

from .history_view import HistoryView, View, _LayerMask
from .testing_native import small_model

WIDTH = 16


def _packed():
    docs = np.zeros((8, 64), np.int32)
    docs[1, :7] = -1
    docs[1, 47:] = 1
    docs[2, 13:18] = -1  # The same segment ID recurs after a gap.
    docs[2, 60:] = -1
    docs[3, 23:33] = 1
    docs[4] = np.arange(64) // WIDTH
    docs[5] = -1
    docs[6, 30:33] = -1
    docs[7, 1:] = 1
    return docs


def _allowed(docs, mode):
    """Directly mark the chronological old or recent keys, with no slot shifts."""
    allowed = np.zeros((*docs.shape, docs.shape[1]), dtype=bool)
    for b, row in enumerate(docs):
        start = 0
        for i, doc in enumerate(row):
            if i and doc != row[i - 1]:
                start = i
            if doc < 0:
                continue
            size = i - start + 1
            count = size if size <= WIDTH else max(WIDTH, size - WIDTH)
            left = start if mode == View.FAR else i + 1 - count
            allowed[b, i, left : left + count] = True
    return allowed


@pytest.mark.parametrize("mode", list(View))
def test_packed_slots_have_monotone_bounds_and_unique_causal_sources(mode):
    docs = _packed()
    batch, length = docs.shape
    expected = _allowed(docs, mode)
    rule = HistoryView(mode, layer=2, width=WIDTH)
    with use_cpu_devices(1), jax.set_mesh(compact_grug_mesh()):
        mask = AttentionMask.causal().with_segment_ids(jnp.asarray(docs))
        lower, valid = fa4_cute_segment_bounds(mask, batch_size=batch, seq_len=length, sliding_window=None)
        positions = jnp.broadcast_to(jnp.arange(length)[None, :, None, None], (batch, length, 1, 1))
        k, v, bound = jax.device_get(jax.jit(rule.slots)(positions, positions + 100, lower, valid))
        np.testing.assert_array_equal(k + 100, v)
        assert np.all(np.diff(bound, axis=1) >= 0)
        np.testing.assert_array_equal(bound[docs < 0], np.asarray(lower)[docs < 0])
        for b, i in zip(*np.where(docs >= 0), strict=True):
            keys = k[b, bound[b, i] : i + 1, 0, 0]
            np.testing.assert_array_equal(np.sort(keys), np.flatnonzero(expected[b, i]))


def _dense(q, k, v, select, upstream):
    """Attention and XSA against the native query's V, before any reassignment of slots."""
    k = jnp.repeat(k, 2, axis=2)
    v = jnp.repeat(v, 2, axis=2)
    score = jnp.einsum("bthd,bshd->bhts", q, k) * (q.shape[-1] ** -0.5)
    prob = jax.nn.softmax(jnp.where(select[:, None], score, -1e9), axis=-1)
    read = jnp.einsum("bhts,bshd->bthd", prob, v)
    dot = jnp.sum(read * v, axis=-1, keepdims=True)
    output = read - v * (dot / (jnp.sum(v**2, axis=-1, keepdims=True) + 1e-6))
    return jnp.sum(output * upstream), output


@pytest.mark.multidevice
@pytest.mark.timeout(240)
@pytest.mark.parametrize("mode", list(View))
def test_cp_permutation_and_xsa_gradients_match_dense_unshifted_reference(mode):
    rng = np.random.default_rng(29)
    docs = _packed()
    cfg = small_model()
    inputs = [rng.normal(size=(*docs.shape, heads, 8)).astype(np.float32) for heads in (4, 2, 2, 4)]
    inputs[-1][docs < 0] = 0
    objective = HistoryView(mode, layer=2, width=WIDTH)
    expected = jax.value_and_grad(_dense, argnums=(0, 1, 2), has_aux=True)
    (_, reference), grads = jax.device_get(expected(*inputs[:3], _allowed(docs, mode), inputs[-1]))

    def compute(q, k, v, upstream, segments):
        spec = P(grug._BATCH_AXES, "context")
        mask = AttentionMask.causal().with_segment_ids(segments)
        bounds = fa4_cute_segment_bounds(mask, batch_size=docs.shape[0], seq_len=docs.shape[1], sliding_window=None)
        marked = _LayerMask(
            is_causal=True,
            segment_ids=mask.segment_ids,
            fa4_bounds=jax.tree.map(lambda x: jax.sharding.reshard(x, spec), bounds),
            selected=jax.sharding.reshard(jnp.array(True), P()),
        )
        output = grug._exclusive_attention(cfg, "context", q, k, v, marked)
        return jnp.sum(output * upstream), output

    with use_cpu_devices(8), objective.patch():
        for cp in (4, 8):
            with jax.set_mesh(mesh := compact_grug_mesh(context_axis_size=cp)):
                layout = NamedSharding(mesh, P(grug._BATCH_AXES, "context", None, None))
                tensors = (jax.device_put(x, layout) for x in inputs)
                ids = jax.device_put(docs, NamedSharding(mesh, P(grug._BATCH_AXES)))
                run = jax.jit(jax.value_and_grad(compute, argnums=(0, 1, 2), has_aux=True))
                (_, out), actual = jax.device_get(run(*tensors, ids))
                np.testing.assert_allclose(out[docs >= 0], reference[docs >= 0], rtol=5e-6, atol=1e-6)
                for dx, target in zip(actual, grads, strict=True):
                    np.testing.assert_allclose(dx, target, rtol=1e-5, atol=2e-6)


@pytest.mark.multidevice
@pytest.mark.timeout(300)
def test_training_step_keeps_native_checkpoint_and_reports_exact_exposure():
    """Exercise two donated train steps with pinned state and context-parallel K/V gradients."""
    config = replace(
        small_model(),
        num_experts=8,
        num_layers=3,
        max_seq_len=64,
        moe_implementation="fixed_all_to_all",
        capacity_factor=4.0,
        report_capacity_overflow=True,
        log_scaling_n_floor=8,
        log_scaling_alpha=0.2,
        log_scaling_power=1.0,
    )
    tokens = np.random.default_rng(23).integers(config.vocab_size, size=(2, 64), dtype=np.int32)
    docs = np.zeros_like(tokens)
    docs[1, :17] = 1
    weights = np.ones_like(tokens, np.float32)
    weights[:, -1] = weights[1, 16] = 0
    n = np.arange(1, 65) + np.zeros_like(tokens)
    n[1, 17:] -= 17
    late = n > WIDTH
    rule = HistoryView(View.FAR, layer=2, width=WIDTH, sample_stride=4)
    optimizer = optax.adam(0.001)
    policy = jmp.get_policy("params=bfloat16,compute=bfloat16,output=bfloat16")
    master = trainer.MasterParamMode.FP32_PINNED_HOST
    with use_cpu_devices(8), jax.set_mesh(mesh := compact_grug_mesh(context_axis_size=8)):
        layout = NamedSharding(mesh, P(grug._BATCH_AXES, None))
        ids, loss, segments = (jax.device_put(x, layout) for x in (tokens, weights, docs))
        batch = GrugLmExample(ids, loss, AttentionMask.causal().with_segment_ids(segments))

        def initialize(key):
            return trainer.initial_state(
                config,
                optimizer=optimizer,
                mp=policy,
                key=key,
                ema_beta=None,
                offload_opt_state=True,
                master_param_mode=master,
            )

        state = jax.jit(initialize)(jax.random.key(8))
        schema = jax.tree.structure(state.params)
        with rule.patch():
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
                assert state.master_params is not None
                assert state.master_params.output_proj.sharding.memory_kind == "pinned_host"
                assert state.pending_qb_betas.sharding.memory_kind == "device"
                assert stats["train/aux_loss"] == 0
                assert np.isfinite(stats["train/loss"])
                assert stats["train/aux/active_mass"] == weights[late].sum()
                assert stats["train/aux/long_mass"] == weights[n >= 2 * WIDTH].sum()
                assert stats["train/aux/shifted_slots"] == late.sum()
                unique = np.clip(n - WIDTH, 0, WIDTH).sum()
                assert stats["train/aux/unique_pairs"] == unique
                assert stats["train/aux/retained_pairs"] == n.sum() - unique
                for name, selected in (("short", ~late), ("late", late)):
                    assert stats[f"train/aux/{name}_sample_mass"] == (weights * selected)[:, 1::4].sum()
                    assert 0 < stats[f"train/aux/{name}_sample_ce"] < np.inf


def test_patched_training_changes_only_late_predictions_and_leaves_native_inference_alone():
    config = replace(small_model(), num_layers=3, max_seq_len=64, capacity_factor=4.0)
    tokens = np.random.default_rng(37).integers(config.vocab_size, size=(1, 64), dtype=np.int32)
    docs = np.zeros_like(tokens)
    docs[:, 39:] = 1
    rule = HistoryView(View.NEAR, layer=2, width=WIDTH, sample_stride=4)
    with use_cpu_devices(1), jax.set_mesh(mesh := compact_grug_mesh()):
        model = grug.Transformer.init(config, key=jax.random.key(42))
        layout = NamedSharding(mesh, P(grug._BATCH_AXES, None))
        ids, weights, segments = (jax.device_put(x, layout) for x in (tokens, np.ones_like(tokens, np.float32), docs))
        mask = AttentionMask.causal().with_segment_ids(segments)

        @jax.jit
        def hidden(m):
            return m(ids, mask)[0]

        @jax.jit
        def training_loss(m):
            return m.next_token_loss(ids, weights, mask=mask, auxiliary_loss=rule, return_router_metrics=True)

        original = np.asarray(hidden(model))
        with rule.patch():
            np.testing.assert_array_equal(hidden(model), original)
            modified = np.asarray(hidden(rule.apply(model)))
            # Each packed document has its own native prefix. Earlier changes
            # cannot cross a segment boundary into a short prefix.
            short = np.arange(64) % 39 < WIDTH
            np.testing.assert_array_equal(original[:, short], modified[:, short])
            assert np.any(original[:, ~short] != modified[:, ~short])
            loss, stats = training_loss(model)
            assert stats["train/aux/shifted_slots"] == 0
            assert stats["train/aux/active_mass"] > 0
            assert loss == stats["train/cross_entropy_loss"]
        np.testing.assert_array_equal(hidden(model), original)
        with pytest.raises(ValueError, match="dedicated training worker"):
            training_loss(model)
