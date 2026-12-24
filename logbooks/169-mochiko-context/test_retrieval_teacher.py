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
from scipy.special import log_softmax

from experiments.grug.moe_hero_ep import train as grug
from experiments.grug.moe_hero_ep.model import _BATCH_AXES, _LM_HEAD_PARTITION_SPEC

from .retrieval_teacher import Teacher, TeacherObjective
from .teacher_windows import WindowPlan
from .testing_native import small_model

PLAN = WindowPlan(windows=8, block=8, bridge=8, labels=8, start=32, stride=24, distance=8)


def _rows(plan, batch, length):
    rng = np.random.default_rng(5)
    tokens = rng.integers(32, size=(batch, length), dtype=np.int32)
    weights = rng.choice(np.array([0.0, 0.5, 1.0, 2.0], np.float32), size=tokens.shape)
    for i in range(plan.windows):
        start = plan.start + i * plan.stride
        tokens[:, start - plan.bridge : start] = tokens[:, : plan.bridge]
    docs = np.zeros_like(tokens)
    docs[-1, :] = -1
    weights[-1, :] = weights[:, -1] = 0
    return tokens, docs, weights


def test_paired_inputs_are_isolated_and_causal_with_shifted_weights():
    rule = TeacherObjective(Teacher.AUDIT, PLAN)
    tokens, docs, weights = _rows(PLAN, 3, 256)
    tokens[0, 24:32] = tokens[0, :8] = np.arange(8)
    tokens[0, 8:16] = np.arange(50, 58)
    tokens[0, 32:36] = [0, 1, 2, 3]
    docs[1, 34:] = 1
    weights[0, 31:39] = [0, 0.5, 2, 1, 1, 0, 0, 2]
    views = rule.prepare(*map(jnp.asarray, (tokens, docs, weights)))
    np.testing.assert_array_equal(views.tokens[0, :24], np.r_[tokens[0, :8], tokens[0, 24:40]])
    np.testing.assert_array_equal(views.tokens[0, 24:48], np.r_[tokens[0, 8:16], tokens[0, 24:40]])
    np.testing.assert_array_equal(views.segments[0, :48], np.repeat([0, 1], 24))
    np.testing.assert_array_equal(views.segments[1, :48], -1)
    np.testing.assert_array_equal(views.segments[2], -1)
    np.testing.assert_array_equal(views.sample.positions[0, :8], np.arange(31, 39))
    np.testing.assert_array_equal(abs(views.sample.weights[0, :8]), weights[0, 31:39])
    np.testing.assert_array_equal(views.sample.weights[1:, :8], 0)
    np.testing.assert_array_equal(views.copied[0, :4], [False, False, False, True])
    tokens[0, 32:] = 12
    changed = rule.prepare(*map(jnp.asarray, (tokens, docs, weights)))
    np.testing.assert_array_equal(changed.tokens[0, :16], views.tokens[0, :16])
    np.testing.assert_array_equal(changed.tokens[0, 24:40], views.tokens[0, 24:40])
    np.testing.assert_array_equal(changed.sample.weights[0, :8], views.sample.weights[0, :8])
    assert not changed.copied[0, 3]


@pytest.mark.multidevice
@pytest.mark.timeout(300)
def test_real_cp8_optimizer_audit_is_native_and_training_updates_backbone_only():
    config = replace(
        small_model(),
        num_experts=8,
        num_layers=1,
        max_seq_len=384,
        moe_implementation="fixed_all_to_all",
        capacity_factor=4.0,
        report_capacity_overflow=True,
    )
    mp = jmp.get_policy("p=f32,c=bf16")
    optimizer = optax.sgd(learning_rate=0.1)
    with use_cpu_devices(8), jax.set_mesh(mesh := compact_grug_mesh(context_axis_size=8)):
        layout = NamedSharding(mesh, P(_BATCH_AXES, None))
        ids, docs, weights = (jax.device_put(x, layout) for x in _rows(PLAN, 2, 256))
        batch = GrugLmExample(ids, weights, AttentionMask.causal().with_segment_ids(docs))

        def run(objective):
            state = grug.initial_state(config, optimizer=optimizer, mp=mp, key=jax.random.key(226), ema_beta=None)
            step = grug._make_train_step(optimizer, mp, z_loss_weight=0.01, ema_beta=None, auxiliary_loss=objective)
            updated, metrics, _ = step(state, batch)
            return updated, metrics

        baseline, original = run(None)
        audit, metrics = run(TeacherObjective(Teacher.AUDIT, PLAN))
        assert metrics["train/aux_loss"] == 0
        assert metrics["train/aux/window_fraction"] == 0.5
        assert metrics["train/aux/active_mass"] > 0 and metrics["train/aux/noncopy_mass"] > 0
        assert metrics["train/aux/teacher_drop_fraction"] == 0
        np.testing.assert_array_equal(metrics["train/loss"], original["train/loss"])
        for a, b in zip(jax.tree.leaves(audit), jax.tree.leaves(baseline), strict=True):
            np.testing.assert_array_equal(a, b)

        trained, active = run(TeacherObjective(Teacher.ALIGNED, PLAN))
        np.testing.assert_array_equal(trained.pending_qb_betas, baseline.pending_qb_betas)
        np.testing.assert_array_equal(trained.params.output_proj, baseline.params.output_proj)
        np.testing.assert_array_equal(active["train/cross_entropy_loss"], original["train/cross_entropy_loss"])
        assert active["train/aux_loss"] > 0
        assert np.any(np.asarray(trained.params.token_embed) != np.asarray(baseline.params.token_embed))


def _reference(rule, states, teachers, head, tokens, weights, views):
    """Enumerate the KL, fixed-teacher gradient and signed predictor gains in FP64."""
    plan = rule.plan
    active = np.abs(views.sample.weights)
    grad = np.zeros_like(states, dtype=np.float64)
    reference = {
        "supervised_mass": weights.sum(),
        "active_mass": active.sum(),
        "positive_mass": np.maximum(views.sample.weights, 0).sum(),
        "noncopy_mass": active[~views.copied].sum(),
    }
    sums = {
        "kl": 0.0,
        "native_ce": 0.0,
        "teacher_advantage": 0.0,
        "aligned_gain": 0.0,
        "reversed_gain": 0.0,
        "randomized_gain": 0.0,
        "noncopy_aligned_gain": 0.0,
    }
    head = head.astype(np.float64)
    length = plan.block + plan.bridge + plan.labels
    for b in range(len(tokens)):
        for slot in range(plan.windows):
            idx = slice(slot * plan.labels, (slot + 1) * plan.labels)
            position = views.sample.positions[b, idx]
            weight = active[b, idx]
            if not np.any(weight):
                continue
            target = tokens[b, position + 1]
            previous = (2 * slot + 1) * length - plan.labels - 1 + np.arange(plan.labels)
            correct = log_softmax(teachers[b, previous] @ head, axis=-1)
            decoy = log_softmax(teachers[b, previous + length] @ head, axis=-1)
            baseline = log_softmax(states[b, position] @ head, axis=-1)
            tilt = 0.5 * np.clip(correct - decoy, -1, 1)
            plus = log_softmax(baseline + tilt, axis=-1)
            minus = log_softmax(baseline - tilt, axis=-1)
            random = plus if views.sample.weights[b, idx].sum() > 0 else minus
            teacher = random if rule.mode == Teacher.RANDOMIZED else plus
            gold = (np.arange(plan.labels), target)
            sums["kl"] += weight @ np.sum(np.exp(teacher) * (teacher - baseline), axis=-1)
            sums["native_ce"] -= weight @ baseline[gold]
            sums["teacher_advantage"] += weight @ (correct - decoy)[gold]
            sums["aligned_gain"] += weight @ (plus - baseline)[gold]
            sums["reversed_gain"] += weight @ (minus - baseline)[gold]
            sums["randomized_gain"] += weight @ (random - baseline)[gold]
            sums["noncopy_aligned_gain"] += (weight * ~views.copied[b, idx]) @ (plus - baseline)[gold]
            if rule.mode != Teacher.AUDIT:
                grad[b, position] = (2 * weight[:, None] / weights.sum()) * (
                    (np.exp(baseline) - np.exp(teacher)) @ head.T
                )
    for name, value in sums.items():
        reference[name] = value / reference["noncopy_mass" if name.startswith("noncopy") else "active_mass"]
    return 0 if rule.mode == Teacher.AUDIT else 2 * sums["kl"] / weights.sum(), reference, grad


@pytest.mark.multidevice
@pytest.mark.timeout(240)
def test_tilted_distribution_and_sharded_gradients_match_direct_enumeration():
    # CP8 splits the first block of student predictors across a physical boundary.
    plan = replace(PLAN, start=192, stride=160, labels=144, distance=64)
    tokens, docs, weights = _rows(plan, 8, 1536)
    weights[:, plan.start - 1 : plan.start + 2] = [1, 0, 2]
    weights[-1] = 0
    rng = np.random.default_rng(1)
    states = rng.normal(size=(*tokens.shape, 8)).astype(np.float32)
    length = 2 * plan.windows * (plan.block + plan.bridge + plan.labels)
    teachers = rng.normal(size=(len(tokens), length, 8)).astype(np.float32)
    head = rng.normal(scale=0.28, size=(8, 32)).astype(np.float32)
    rule = TeacherObjective(Teacher.AUDIT, plan)
    samples = jax.device_get(jax.jit(rule.prepare)(*map(jnp.asarray, (tokens, docs, weights))))
    assert np.any(samples.sample.weights < 0) and np.any(samples.sample.weights > 0)
    with use_cpu_devices(8):
        for cp in (1, 4, 8):
            with jax.set_mesh(mesh := compact_grug_mesh(context_axis_size=cp, expert_axis_size=8 // cp)):
                seq = NamedSharding(mesh, P(_BATCH_AXES, "context" if cp > 1 else None))
                row = NamedSharding(mesh, P(_BATCH_AXES))
                inputs = (
                    jax.device_put(states, seq),
                    jax.device_put(teachers, seq),
                    jax.device_put(head, NamedSharding(mesh, _LM_HEAD_PARTITION_SPEC)),
                    jax.device_put(tokens, row),
                    jax.device_put(weights, row),
                    jax.device_put(samples, row),
                )
                for mode in Teacher:
                    arm = replace(rule, mode=mode)
                    value, expected, grad = _reference(arm, states, teachers, head, tokens, weights, samples)
                    fn = jax.jit(jax.value_and_grad(arm.terms, argnums=(0, 1, 2), has_aux=True))
                    (loss, stats), (student, other, out) = jax.device_get(fn(*inputs))
                    np.testing.assert_allclose(loss, value, atol=5e-8)
                    for key, target in expected.items():
                        np.testing.assert_allclose(stats[key], target, rtol=1e-6, atol=1e-7, err_msg=key)
                    assert stats["early_mass"] + stats["later_mass"] == stats["active_mass"]
                    np.testing.assert_allclose(student, grad, rtol=1e-5, atol=1e-10)
                    np.testing.assert_array_equal(other, 0)
                    np.testing.assert_array_equal(out, 0)
