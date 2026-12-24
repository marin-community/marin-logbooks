# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end gradient and checkpoint checks for sparse attention supervision."""

from dataclasses import replace

import jax
import jmp
import numpy as np
import optax
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask
from levanter.grug.grug_moe import MOE_DROPPED_ASSIGNMENTS_METRIC
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep import model as grug
from experiments.grug.moe_hero_ep import train as trainer

from .cue_training import Cue, CueTraining
from .testing_native import small_model


def _batch(mesh, repeat: bool):
    # Independent rows. The same cue crosses a document boundary only on row 1.
    ids = np.tile(np.arange(64, dtype=np.int32), (2, 1))
    if repeat:
        ids[:, 56:61] = ids[:, 4:9]
    weights = np.zeros_like(ids, np.float32)
    weights[:, 59] = 1.0
    tags = np.zeros_like(ids)
    tags[1, 20:] = 1
    layout = NamedSharding(mesh, P(grug._BATCH_AXES, None))
    tokens, mass, segments = (jax.device_put(x, layout) for x in (ids, weights, tags))
    return GrugLmExample(tokens, mass, AttentionMask.causal().with_segment_ids(segments))


def _config():
    return replace(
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
        global_kv_heads=1,
        local_kv_heads=2,
    )


def _objective(mode):
    return CueTraining(mode, layer=2, count=4, guard=16, negatives=7)


@pytest.mark.timeout(300)
def test_native_loss_and_gradients_when_cues_are_audited_or_absent():
    with use_cpu_devices(1), jax.set_mesh(mesh := compact_grug_mesh()):
        model = grug.Transformer.init(_config(), key=jax.random.key(23))
        batch = _batch(mesh, True)
        empty = _batch(mesh, False)

        def compute(m, data, rule):
            return m.next_token_loss(
                data.tokens, data.loss_weight, mask=data.attn_mask, auxiliary_loss=rule, return_router_metrics=True
            )

        def evaluate(rule):
            return jax.jit(jax.value_and_grad(lambda m, data: compute(m, data, rule), has_aux=True))

        native = evaluate(None)
        (ref, reference), gradients = native(model, batch)
        (empty_ref, _), _ = native(model, empty)
        reference_q = np.asarray(gradients.stacked_blocks.stacked.attn.w_q)
        objectives = []
        for mode in Cue:
            rule = _objective(mode)
            with rule.patch():
                run = evaluate(rule)
                (value, scores), grad = run(model, batch)
                (no_cues, unused), _ = run(model, empty)
                np.testing.assert_array_equal(no_cues, empty_ref)
                assert unused["train/aux/cue_count"] == 0 and unused["train/aux_loss"] == 0
                np.testing.assert_array_equal(scores["train/cross_entropy_loss"], reference["train/cross_entropy_loss"])
                assert scores["train/aux/cue_max_drops"] == np.max(reference[MOE_DROPPED_ASSIGNMENTS_METRIC])
                assert scores["train/aux/cue_count"] == scores["train/aux/cue_matches"] == 1
                assert scores["train/aux/cue_shifted_matches"] == 0
                q = np.asarray(grad.stacked_blocks.stacked.attn.w_q)
                if mode == Cue.AUDIT:
                    np.testing.assert_array_equal(value, ref)
                    np.testing.assert_array_equal(q, reference_q)
                else:
                    assert scores["train/aux_loss"] > 0
                    assert value > ref
                    np.testing.assert_array_equal(q[2], reference_q[2])
                    assert np.linalg.norm(q[1] - reference_q[1]) > 0
                    objectives.append(float(scores["train/aux_loss"]))
            # The public training path must revert after leaving the worker hook.
            np.testing.assert_array_equal(evaluate(None)(model, batch)[0][0], ref)
        assert objectives[0] != objectives[1]


@pytest.mark.multidevice
@pytest.mark.timeout(300)
def test_gradient_step_through_packed_context_shards_with_host_offload():
    config = _config()
    rule = _objective(Cue.ALIGNED)
    optimizer = optax.adam(0.001)
    policy = jmp.get_policy("params=bfloat16,compute=bfloat16,output=bfloat16")
    master = trainer.MasterParamMode.FP32_PINNED_HOST
    with use_cpu_devices(8), jax.set_mesh(mesh := compact_grug_mesh(context_axis_size=8)), rule.patch():
        batch = _batch(mesh, True)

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

        state = jax.jit(initialize)(jax.random.key(72))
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
            assert stats["train/aux/cue_matches"] == stats["train/aux/cue_mass"] == 1
            assert 0 < stats["train/aux_loss"] < np.inf
            assert np.isfinite(stats["train/loss"])
