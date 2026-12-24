# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import cloudpickle
import draccus
import equinox as eqx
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
from scipy.special import logsumexp, softmax

from experiments.grug.moe_hero_ep import train as grug
from experiments.grug.moe_hero_ep.model import _BATCH_AXES, Transformer

from .distant_choice import Choice, ChoiceObjective, candidate_support, sample_predictors
from .testing_native import small_model


def test_dispatch_preserves_choice_and_distinguishes_matched_controls():
    fingerprints = set()
    for mode in Choice:
        trainer = dataclasses.replace(grug.GrugTrainerConfig(), auxiliary_loss=ChoiceObjective(mode))
        worker = cloudpickle.loads(cloudpickle.dumps(trainer))
        assert draccus.encode(worker)["auxiliary_loss"]["mode"] == mode
        fingerprints.add(canonical_json(worker))
    assert len(fingerprints) == len(Choice)


def test_candidates_ignore_future_and_drop_any_recent_or_out_of_document_id():
    # Index 7 sees 2 twice (including a recent use), 3 exactly at the cutoff,
    # and 4 only in the previous document. The next label changes across rows.
    ids = jnp.array([[4, 1, 2, 1, 3, 2, 0, 5, 1, 4], [4, 1, 2, 1, 3, 2, 0, 5, 6, 3]])
    starts = jnp.ones_like(ids).at[:, 0].set(0)
    actual = candidate_support(ids, starts, jnp.array([[7], [7]]), guard=3, vocab_size=7)
    expected = np.array([False, True, False, True, False, False, False])
    np.testing.assert_array_equal(actual[:, 0], np.stack([expected, expected]))


def test_sample_follows_shifted_predictors_with_correct_inclusion_weights():
    # The eleven-token cycle gives 37 candidates, including the final label.
    # Supervision at predictor 12 is turned off. Reposition the documents in a
    # different batch order, changing both padding boundaries.
    width = 48
    cycles = np.stack([np.arange(width) % 11, np.arange(width) % 11 + 20]).astype(np.int32)

    def draw(offset, reverse, seed):
        tokens = np.pad(cycles[::reverse], ((0, 0), (offset, 8 - offset)), constant_values=61)
        segments = np.full_like(tokens, -1)
        segments[:, offset : offset + width] = 0
        weights = np.full_like(tokens, 0.5, dtype=np.float32)
        weights[:, offset + 12] = 0.0
        mask = AttentionMask.causal().with_segment_ids(jnp.asarray(segments))
        starts, valid = fa4_cute_segment_bounds(mask, batch_size=2, seq_len=tokens.shape[1], sliding_window=None)
        sample = sample_predictors(
            jnp.asarray(tokens), jnp.asarray(weights), starts, valid, guard=10, predictors=8, seed=seed
        )
        np.testing.assert_array_equal(sample.counts, [36, 36])
        np.testing.assert_array_equal(sample.weights, np.full((2, 8), 0.5 * 36 / 8))
        positions = np.asarray(sample.positions)[::reverse] - offset
        for row in positions:
            assert len(set(row)) == 8 and set(row) <= set(range(10, 47)) - {12}
        return positions

    reference = draw(0, 1, 169)
    np.testing.assert_array_equal(draw(8, -1, 169), reference)
    assert not np.array_equal(draw(0, 1, 170), reference)


def _packed_batch():
    tokens = np.array(
        [
            [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0],
            [1, 2, 3, 4, 1, 2, 3, 4, 1, 0, 5, 0, 3, 8, 9, 5],
            [1, 2, 3, 4, 1, 5, 6, 7, 2, 3, 4, 1, 2, 7, 6, 0],
            [1, 2, 3, 4, 1, 5, 6, 7, 2, 3, 4, 1, 2, 7, 6, 0],
        ],
        dtype=np.int32,
    )
    segments = np.zeros_like(tokens)
    segments[1, 4:8] = 1  # Segment ID 0 resumes as a fresh run.
    segments[2, 4:8] = -1
    segments[2, 12:] = 1
    segments[3] = -1
    weights = np.ones_like(tokens, dtype=np.float32)
    weights[0, 6] = 0.0
    weights[1, 14] = 0.25
    return tokens, weights, segments


def _reference(hidden, head, aux):
    """Direct enumeration, including fractional loss weights and the final label."""
    tokens, weights, segments = _packed_batch()
    gradient = np.zeros_like(hidden, dtype=np.float64)
    total = mass = count = 0
    for b in range(tokens.shape[0]):
        last = {}
        for i in range(tokens.shape[1] - 1):
            if i == 0 or segments[b, i] != segments[b, i - 1]:
                last.clear()
            last[tokens[b, i]] = i
            if segments[b, i] < 0 or segments[b, i + 1] != segments[b, i] or not weights[b, i]:
                continue
            candidates = [t for t, p in last.items() if i - p >= aux.guard]
            target = tokens[b, i + 1]
            if target not in candidates:
                continue
            if aux.mode == Choice.UNRESTRICTED:
                candidates = list(range(head.shape[1]))
            logits = hidden[b, i].astype(np.float64) @ head[:, candidates]
            total += weights[b, i] * (logsumexp(logits) - logits[candidates.index(target)])
            mass += weights[b, i]
            count += 1
            gradient[b, i] = weights[b, i] * (head[:, candidates] @ softmax(logits) - head[:, target])
    scale = aux.strength / tokens.size
    return scale * total, scale * gradient, total / mass, count / tokens.size


def _run_objective(hidden, head, aux, cp):
    mesh = compact_grug_mesh(expert_axis_size=4 // cp, context_axis_size=cp, replica_axis_size=1)
    with jax.set_mesh(mesh):
        model = Transformer.init(small_model(), key=jax.random.key(176))
        layout = NamedSharding(mesh, P(_BATCH_AXES, "context" if cp > 1 else None))

        def loss(states, output, ids, weights, segments):
            mask = AttentionMask.causal().with_segment_ids(segments)
            return aux(eqx.tree_at(lambda m: m.output_proj, model, output), states, ids, weights, mask)

        evaluate = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))
        result = evaluate(
            jax.device_put(hidden, layout),
            jax.device_put(head, model.output_proj.sharding),
            *(jax.device_put(x, layout) for x in _packed_batch()),
        )
        return jax.device_get(result)


@pytest.mark.multidevice
@pytest.mark.timeout(240)
@pytest.mark.parametrize("mode", list(Choice))
def test_loss_and_gradients_match_direct_enumeration_and_cp4_subsample(mode):
    rng = np.random.default_rng(123)
    hidden = rng.normal(size=(4, 16, 32)).astype(np.float32)
    head = rng.normal(scale=0.1, size=(32, 64)).astype(np.float32)
    aux = ChoiceObjective(mode, guard=3, predictors=12)
    loss, grad, ce, fraction = _reference(hidden, head, aux)
    with use_cpu_devices(4):
        (extra, metrics), (states_grad, head_grad) = _run_objective(hidden, head, aux, 4)
        np.testing.assert_allclose(extra, loss, rtol=1e-6)
        np.testing.assert_allclose(metrics["choice_ce"], ce, rtol=1e-6)
        np.testing.assert_allclose(metrics["eligible_fraction"], fraction)
        np.testing.assert_allclose(states_grad, grad, atol=1e-9, rtol=1e-5)
        np.testing.assert_array_equal(head_grad, np.zeros_like(head))

        sampled = dataclasses.replace(aux, predictors=4)
        reference = _run_objective(hidden, head, sampled, 1)
        actual = _run_objective(hidden, head, sampled, 4)
        for expected, value in zip(jax.tree.leaves(reference), jax.tree.leaves(actual), strict=True):
            np.testing.assert_allclose(value, expected, atol=1e-9, rtol=1e-6)


@pytest.mark.multidevice
@pytest.mark.timeout(240)
def test_training_step_updates_backbone_only_and_skips_ineligible_rows():
    config = dataclasses.replace(
        small_model(), moe_implementation="fixed_all_to_all", capacity_factor=4.0, report_capacity_overflow=True
    )
    aux = ChoiceObjective(Choice.RESTRICTED, guard=3, predictors=4)
    mp = jmp.get_policy("p=f32,c=bf16")
    optimizer = optax.sgd(learning_rate=0.01)
    with use_cpu_devices(4), jax.set_mesh(mesh := compact_grug_mesh(expert_axis_size=4, replica_axis_size=1)):
        layout = NamedSharding(mesh, P(_BATCH_AXES, None))
        ids = np.broadcast_to(np.arange(16, dtype=np.int32) % 5, (8, 16))
        weights = np.ones_like(ids, dtype=np.float32)
        weights[:, -1] = 0
        segments = np.zeros_like(ids)
        segments[::2] = np.arange(16) // 4

        def batch():
            tokens, loss_weight, docs = (jax.device_put(x, layout) for x in (ids, weights, segments))
            return GrugLmExample(tokens, loss_weight, AttentionMask.causal().with_segment_ids(docs))

        def state():
            return grug.initial_state(config, optimizer=optimizer, mp=mp, key=jax.random.key(181), ema_beta=None)

        def step(objective):
            return grug._make_train_step(optimizer, mp, z_loss_weight=1e-4, ema_beta=None, auxiliary_loss=objective)

        base, treatment = step(None), step(aux)
        original, control, _ = base(state(), batch())
        adapted, metrics, _ = treatment(state(), batch())
        np.testing.assert_array_equal(adapted.pending_qb_betas, original.pending_qb_betas)
        np.testing.assert_array_equal(adapted.params.output_proj, original.params.output_proj)
        assert np.max(np.abs(adapted.params.token_embed - original.params.token_embed)) > 0
        assert metrics["train/aux/row_fraction"] == 0.5
        assert metrics["train/aux/eligible_fraction"] == 11 / 32
        assert metrics["train/aux/sample_fraction"] == 4 / 32
        expected = aux.strength * (11 / 32) * metrics["train/aux/choice_ce"]
        np.testing.assert_allclose(metrics["train/loss"] - control["train/loss"], expected, atol=5e-7)

        segments[:] = np.arange(16) // 4
        original, _, _ = base(state(), batch())
        inactive, metrics, _ = treatment(state(), batch())
        assert metrics["train/aux_loss"] == metrics["train/aux/choice_ce"] == 0
        for actual, reference in zip(jax.tree.leaves(inactive.params), jax.tree.leaves(original.params), strict=True):
            assert np.isfinite(actual).all()
            np.testing.assert_array_equal(actual, reference)
