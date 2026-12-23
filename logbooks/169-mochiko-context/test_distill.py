# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import math

import cloudpickle
import draccus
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
from marin.execution.fingerprint import canonical_json
from scipy.special import softmax

from experiments.grug.moe_hero_ep import train as grug
from experiments.grug.moe_hero_ep.model import _BATCH_AXES

from .distill import Distill, DistillObjective, crop_rows, paired_terms, short_probabilities
from .history_ensemble import Rule, causal_bits
from .testing_native import small_model


def test_distillation_arms_survive_worker_dispatch_and_tracker_encoding():
    # Tracker encoding checks the runtime type of a dataclass's optional fields.
    # A protocol without runtime checking breaks training before the first step.
    trainer = grug.GrugTrainerConfig()
    assert "auxiliary_loss" not in canonical_json(trainer)
    assert draccus.encode(trainer)["auxiliary_loss"] is None
    fingerprints = set()
    for mode in Distill:
        arm = dataclasses.replace(trainer, auxiliary_loss=DistillObjective(mode))
        worker = cloudpickle.loads(cloudpickle.dumps(arm))
        assert draccus.encode(worker)["auxiliary_loss"]["mode"] == mode
        fingerprints.add(canonical_json(worker))
    assert len(fingerprints) == len(Distill)


def test_crop_uses_contiguous_document_and_supervised_shifted_targets():
    # Row 0 has exactly one eligible endpoint. Other rows lose it to an
    # unsupervised final predictor, a segment break, or padding.
    floor, width, crop = 16384, 64, 4096
    start = 11
    end = start + floor + width
    tokens = np.broadcast_to(np.arange(end + 8, dtype=np.int32), (4, end + 8))
    segments = np.full_like(tokens, -1)
    segments[:, :start] = 1
    segments[:, start : end + 1] = 2
    segments[2, end] = 3
    segments[3, end] = -1
    weights = np.ones_like(tokens, np.float32)
    weights[0, end - 15] = 0
    weights[1, end - 1] = 0
    starts, valid = fa4_cute_segment_bounds(
        AttentionMask.causal().with_segment_ids(jnp.asarray(segments)),
        batch_size=len(tokens),
        seq_len=tokens.shape[1],
        sliding_window=None,
    )
    selected = crop_rows(
        jnp.asarray(tokens), jnp.asarray(weights), starts, valid, crop=crop, floor=floor, predictors=width
    )
    np.testing.assert_array_equal(selected.tokens[0], np.arange(end - crop, end))
    np.testing.assert_array_equal(selected.positions[0], np.arange(end - width, end))
    np.testing.assert_array_equal(selected.targets[0], np.arange(end - width + 1, end + 1))
    np.testing.assert_array_equal(selected.weights[0], weights[0, end - width : end])
    np.testing.assert_array_equal(selected.weights[1:], 0)
    np.testing.assert_array_equal(selected.segments[1:], -1)


def test_crop_selection_survives_row_balancing_and_changes_to_scored_tokens():
    tokens = np.random.default_rng(340).integers(64, size=(16, 128), dtype=np.int32)

    def positions(ids):
        ids = jnp.asarray(ids)
        return np.asarray(
            crop_rows(ids, jnp.ones_like(ids), jnp.zeros_like(ids), ids >= 0, crop=8, floor=16, predictors=4).positions
        )

    before = positions(tokens)
    assert np.unique(before[:, 0]).size > 1
    assert before.min() >= 16 and before.max() < tokens.shape[1] - 1
    tokens[:, 17:] = 0
    np.testing.assert_array_equal(positions(tokens[::-1]), before[::-1])


def test_adaptive_gate_reproduces_causal_mixture_and_ignores_current_label():
    loss = np.random.default_rng(333).uniform(0.1, 8, size=(2, 64))
    short, full = -loss * math.log(2)
    valid = jnp.ones((1, 64), dtype=bool)
    probability = short_probabilities(jnp.asarray(short[None]), jnp.asarray(full[None]), valid)[0]
    mixture = probability * np.exp(short) + (1 - probability) * np.exp(full)
    expected = causal_bits(loss, Rule(0.5, 0.25, 15 / 16))[-1]
    np.testing.assert_allclose(-np.log2(mixture), expected, atol=2e-6)
    short[31:] -= 40
    changed = short_probabilities(jnp.asarray(short[None]), jnp.asarray(full[None]), valid)[0]
    np.testing.assert_array_equal(changed[:32], probability[:32])
    assert abs(changed[32] - probability[32]) > 0.1
    masked = short_probabilities(jnp.asarray(short[None]), jnp.asarray(full[None]), valid.at[:, 31].set(False))[0]
    short[31] += 100
    again = short_probabilities(jnp.asarray(short[None]), jnp.asarray(full[None]), valid.at[:, 31].set(False))[0]
    np.testing.assert_array_equal(again, masked)


@pytest.mark.parametrize("mode", list(Distill))
def test_only_short_ce_trains_teacher_and_only_kl_trains_full(mode):
    rng = np.random.default_rng(419)
    short, full = rng.normal(size=(2, 2, 7, 11)).astype(np.float32)
    targets = rng.integers(11, size=(2, 7), dtype=np.int32)
    weights = rng.choice(np.array([0, 0.5, 1.0], dtype=np.float32), size=targets.shape)

    def loss(a, b):
        ce, kl, gate = paired_terms(a, b, jnp.asarray(targets), jnp.asarray(weights), mode)
        return jnp.sum(weights * (ce + kl)), gate

    (_, gate), (grad_short, grad_full) = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(short, full)
    teacher = softmax(short.astype(np.float64), axis=-1)
    student = softmax(full.astype(np.float64), axis=-1)
    ce_grad = teacher - np.eye(11)[targets]
    if mode == Distill.CE:
        np.testing.assert_array_equal(gate, 0)
    if mode == Distill.CONSTANT:
        np.testing.assert_allclose(gate, 1 / 3, rtol=1e-7)
    np.testing.assert_allclose(grad_short, weights[..., None] * ce_grad, atol=2e-7)
    np.testing.assert_allclose(grad_full, (weights * gate)[..., None] * (student - teacher), atol=2e-7)


@pytest.mark.multidevice
@pytest.mark.timeout(240)
def test_expert_parallel_step_reuses_full_statistics_and_ignores_ineligible_rows():
    # Exercise full optimizer updates and the pinned Grug CE backward on an explicit EP mesh.
    config = dataclasses.replace(
        small_model(), moe_implementation="fixed_all_to_all", capacity_factor=4.0, report_capacity_overflow=True
    )
    aux = DistillObjective(Distill.ADAPTIVE, crop=8, predictors=4, floor=8)
    mp = jmp.get_policy("p=f32,c=bf16")
    optimizer = optax.sgd(learning_rate=0.01)
    with use_cpu_devices(4), jax.set_mesh(mesh := compact_grug_mesh(expert_axis_size=4, replica_axis_size=1)):
        layout = NamedSharding(mesh, P(_BATCH_AXES, None))
        ids = np.random.default_rng(876).integers(config.vocab_size, size=(8, 16), dtype=np.int32)
        weights = np.ones_like(ids, dtype=np.float32)
        weights[:, -1] = 0
        segments = np.zeros_like(ids)
        segments[::2, 13:] = 1
        segments[1::2, 8:] = 1

        def batch():
            tokens, loss_weight, docs = (jax.device_put(x, layout) for x in (ids, weights, segments))
            return GrugLmExample(tokens, loss_weight, AttentionMask.causal().with_segment_ids(docs))

        def state():
            return grug.initial_state(config, optimizer=optimizer, mp=mp, key=jax.random.key(181), ema_beta=None)

        def step(objective):
            return grug._make_train_step(optimizer, mp, z_loss_weight=1e-4, ema_beta=None, auxiliary_loss=objective)

        base, paired = step(None), step(aux)
        original, control, _ = base(state(), batch())
        adapted, metrics, _ = paired(state(), batch())
        np.testing.assert_array_equal(adapted.pending_qb_betas, original.pending_qb_betas)
        np.testing.assert_allclose(metrics["train/cross_entropy_loss"], control["train/loss"], rtol=1e-6)
        assert metrics["train/aux/row_fraction"] == 0.5
        assert metrics["train/aux/gated_kl"] > 0
        scale = 0.05 * math.sqrt(4 / 16)
        expected = scale * 0.5 * (metrics["train/aux/short_ce"] + metrics["train/aux/gated_kl"])
        np.testing.assert_allclose(metrics["train/loss"] - control["train/loss"], expected, atol=5e-7)
        assert np.max(np.abs(adapted.params.output_proj - original.params.output_proj)) > 1e-6

        segments[:, 8:] = 1
        original, control, _ = base(state(), batch())
        inactive, metrics, _ = paired(state(), batch())
        assert metrics["train/aux_loss"] == 0
        np.testing.assert_allclose(metrics["train/loss"], control["train/loss"], rtol=1e-6)
        for actual, reference in zip(jax.tree.leaves(inactive.params), jax.tree.leaves(original.params), strict=True):
            assert np.isfinite(actual).all()
            np.testing.assert_array_equal(actual, reference)
