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
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep import train as grug
from experiments.grug.moe_hero_ep.model import _BATCH_AXES

from .evidence_loss import Evidence, EvidenceObjective
from .testing_native import small_model

TEST = EvidenceObjective(Evidence.AUDIT, width=16, min_full=24, min_cut=10, lookback=3, delay=4, prefix=6, threshold=2.0)


@pytest.mark.multidevice
def test_audit_keeps_donated_qb_betas_separate_from_pinned_router_moment():
    # The D1024 step returns an offloaded Adam moment before identically shaped device QB betas.
    def step(betas, weights):
        audit = TEST.terms(weights, weights, weights, weights > 0)
        moment = grug._tree_to_memory_kind(betas + 1, "pinned_host")
        return moment, betas * 2, audit

    with use_cpu_devices(8), jax.set_mesh(mesh := compact_grug_mesh(context_axis_size=8)):
        betas = jax.device_put(np.full((12, 384), 3.0, np.float32), NamedSharding(mesh, P()))
        weights = jax.device_put(np.ones((8, 64), np.float32), NamedSharding(mesh, P(_BATCH_AXES)))
        moment, updated, (loss, _) = jax.jit(step, donate_argnums=(0,))(betas, weights)
        assert moment.sharding.memory_kind == "pinned_host"
        assert updated.sharding.memory_kind == "device"
        np.testing.assert_array_equal(moment, 4)
        np.testing.assert_array_equal(updated, 6)
        assert loss == 0


@pytest.mark.multidevice
@pytest.mark.timeout(300)
def test_real_grug_step_keeps_audit_gradient_and_original_router_updates_on_cp8():
    config = replace(
        small_model(),
        num_experts=8,
        num_layers=1,
        max_seq_len=64,
        moe_implementation="fixed_all_to_all",
        capacity_factor=4.0,
        report_capacity_overflow=True,
    )
    mp = jmp.get_policy("p=f32,c=bf16")
    optimizer = optax.sgd(learning_rate=0.01)
    with use_cpu_devices(8), jax.set_mesh(mesh := compact_grug_mesh(context_axis_size=8)):
        layout = NamedSharding(mesh, P(_BATCH_AXES, None))
        tokens = np.random.default_rng(22).integers(64, size=(2, 64), dtype=np.int32)
        segments = np.zeros_like(tokens)
        segments[1, 32:] = 1
        weights = np.ones_like(tokens, np.float32)
        weights[:, -1] = weights[1, 31] = 0
        ids, loss_weight, docs = (jax.device_put(a, layout) for a in (tokens, weights, segments))
        batch = GrugLmExample(ids, loss_weight, AttentionMask.causal().with_segment_ids(docs))

        def run(rule):
            state = grug.initial_state(config, optimizer=optimizer, mp=mp, key=jax.random.key(22), ema_beta=None)
            step = grug._make_train_step(optimizer, mp, z_loss_weight=0.01, ema_beta=None, auxiliary_loss=rule)
            updated, metrics, _ = step(state, batch)
            return updated, metrics

        native, baseline = run(None)
        audit, metrics = run(TEST)
        assert metrics["train/aux_loss"] == 0
        assert metrics["train/aux/plain_mass"] > 0 and metrics["train/aux/current_mass"] > 0
        assert metrics["train/aux/cut_drop_fraction"] == metrics["train/aux/cut_overflow_rate_mean"] == 0
        np.testing.assert_array_equal(metrics["train/loss"], baseline["train/loss"])
        for a, b in zip(jax.tree.leaves(audit), jax.tree.leaves(native), strict=True):
            np.testing.assert_array_equal(a, b)

        active, changed = run(replace(TEST, mode=Evidence.CURRENT))
        np.testing.assert_array_equal(active.pending_qb_betas, native.pending_qb_betas)
        np.testing.assert_array_equal(changed["train/cross_entropy_loss"], baseline["train/loss"])
        assert np.any(np.asarray(active.params.output_proj) != np.asarray(native.params.output_proj))
        assert np.any(np.asarray(active.params.token_embed) != np.asarray(native.params.token_embed))


def test_phased_boundaries_follow_packed_documents_and_shifted_supervision():
    tokens = np.random.default_rng(41).integers(64, size=(8, 128), dtype=np.int32)
    tokens[0] = 0  # Phase zero. Predictor 31 still predicts the token just across the artificial cut.
    segments = np.zeros_like(tokens)
    segments[0, 35:45] = -1
    segments[0, 79:98] = 1
    weights = np.ones_like(tokens, np.float32)
    weights[:, 30] = 0

    def select(ids, docs, loss):
        return tuple(map(np.asarray, TEST.split(*map(jnp.asarray, (ids, docs, loss)))))

    cuts, positions = select(tokens, segments, weights)
    assert positions[0, 31] and not positions[0, 30]
    assert len(set(np.argmax(cuts[1:] != cuts[1:, :1], axis=1))) > 1
    for b, row in enumerate(segments):
        first_cut = np.argmax(cuts[b] != cuts[b, 0])
        start = 0
        expected = []
        for i, doc in enumerate(row):
            if i and doc != row[i - 1]:
                start = i
            changed = i > 0 and cuts[b, i] != cuts[b, i - 1]
            if doc < 0:
                assert cuts[b, i] == -1
            else:
                assert changed == (i > 0 and (i == start or i % 16 == first_cut % 16))
            visible = min(i - start + 1, (i - first_cut) % 16 + 1)
            next_valid = i + 1 < len(row) and row[i + 1] == doc and doc >= 0
            expected.append(next_valid and i - start >= 24 and visible >= 10 and weights[b, i] > 0)
        np.testing.assert_array_equal(positions[b], expected)
    tokens[:, 24:] = 0
    reordered = select(tokens[::-1], segments[::-1], weights[::-1])
    np.testing.assert_array_equal(cuts, reordered[0][::-1])
    np.testing.assert_array_equal(positions, reordered[1][::-1])


def _reference(full, cut, weights, eligible):
    """Enumerate visible labels and the fixed-weight CE derivatives in FP64."""
    advantage = cut.astype(np.float64) - full.astype(np.float64)
    evidence = np.where(weights > 0, np.clip(advantage, -1.0, 1.0), 0.0)
    gates = {"plain": eligible.astype(np.float64)}
    for name, lag, sign in (("current", 0, 1), ("delayed", 4, 1), ("negative", 0, -1)):
        gate = np.zeros_like(advantage)
        for b, i in zip(*np.where(eligible), strict=True):
            gate[b, i] = np.clip(sign * sum(evidence[b, i - lag - 3 : i - lag]) / 2, 0, 1)
        gates[name] = gate

    total = weights.astype(np.float64).sum()
    stats = {"supervised_mass": total}
    gradients = {Evidence.AUDIT: np.zeros_like(advantage)}
    for name, gate in gates.items():
        mass = (gate * weights).sum()
        stats[f"{name}_mass"] = mass
        stats[f"{name}_advantage"] = (gate * weights * advantage).sum() / mass
        if name in ("current", "delayed"):
            adjusted = weights * (1 + 2 * gate) / 1.04
            stats[f"{name}_ratio"] = adjusted.sum() / total
            stats[f"{name}_moved"] = 0.5 * abs(adjusted / adjusted.sum() - weights.astype(np.float64) / total).sum()
            gradients[Evidence(name)] = (adjusted - weights) / total
    stats["eligible_fraction"] = stats["plain_mass"] / total
    return stats, gradients


@pytest.mark.multidevice
@pytest.mark.timeout(180)
def test_pair_audit_and_causal_gradients_cross_context_shards():
    rng = np.random.default_rng(169)
    full = rng.uniform(0.1, 5.0, size=(8, 128)).astype(np.float32)
    cut = rng.uniform(0.1, 5.0, size=full.shape).astype(np.float32)
    weights = rng.choice(np.array([0, 0.5, 1.0, 2.0], np.float32), size=full.shape)
    weights[:, 25:33] = 1
    weights[:, 30] = 0
    # The first scored label on shard 2 uses both evidence windows on shard 1.
    cut[0, 25:28] = full[0, 25:28] - 2.0
    cut[0, 29:32] = full[0, 29:32] + np.array([5.0, -8.0, 0.5])
    eligible = (np.arange(128) >= 31) & (weights > 0)
    expected, gradients = _reference(full, cut, weights, eligible)

    with use_cpu_devices(8):
        for cp in (1, 8):
            with jax.set_mesh(mesh := compact_grug_mesh(context_axis_size=cp)):
                sequence = NamedSharding(mesh, P(_BATCH_AXES, "context" if cp > 1 else None))
                rows = NamedSharding(mesh, P(_BATCH_AXES))
                actual = jax.device_put(full, sequence)
                loss_weight = jax.device_put(weights, rows)
                active = jax.device_put(eligible, rows)
                for mode in Evidence:
                    rule = replace(TEST, mode=mode)
                    fn = jax.jit(jax.value_and_grad(rule.terms, argnums=(0, 1), has_aux=True))
                    (value, metrics), (dx, dy) = fn(actual, jax.device_put(cut, sequence), loss_weight, active)
                    np.testing.assert_allclose(value, np.sum(gradients[mode] * full), rtol=1e-6, atol=2e-7)
                    np.testing.assert_allclose(dx, gradients[mode], rtol=1e-6, atol=1e-10)
                    np.testing.assert_array_equal(dy, 0)
                    for name, target in expected.items():
                        np.testing.assert_allclose(metrics[name], target, rtol=1e-6, atol=2e-7, err_msg=name)
                    if mode == Evidence.AUDIT:
                        continue
                    # A later gate may use this label. It cannot change the label's own coefficient.
                    suffix = np.where(np.arange(128) >= 32, full + 20, cut)
                    suffix[:, 30] = 100  # Earlier but unsupervised.
                    _, (changed, _) = fn(actual, jax.device_put(suffix, sequence), loss_weight, active)
                    before, after = np.asarray(dx), np.asarray(changed)
                    np.testing.assert_array_equal(after[:, :33], before[:, :33])
                    assert np.any(after[:, 40:] != before[:, 40:])
                (value, metrics), (dx, dy) = fn(actual, actual, loss_weight * 0, active)
                assert value == 0 and all(np.isfinite(v) for v in metrics.values())
                np.testing.assert_array_equal(dx, 0)
                np.testing.assert_array_equal(dy, 0)
