# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jmp
import numpy as np
import optax
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask
from levanter.testing.devices import use_cpu_devices

from experiments.grug_sft.special_token_train import _BATCH_AXES, _make_train_step, initial_state
from experiments.june_tpu_67b_a2b.moe.model import GrugModelConfig


@pytest.mark.timeout(300)
def test_accumulated_update_matches_the_whole_batch_update_with_unequal_scored_tokens():
    with use_cpu_devices(4):
        config = GrugModelConfig(
            vocab_size=32,
            hidden_dim=16,
            intermediate_dim=8,
            shared_expert_intermediate_dim=8,
            num_experts=4,
            num_experts_per_token=2,
            num_layers=2,
            num_heads=2,
            num_kv_heads=1,
            head_dim=8,
            max_seq_len=8,
            sliding_window=4,
            capacity_factor=4.0,
            router_z_loss_coef=0.01,
            attention_implementation="reference",
        )
        mesh = Mesh(
            np.asarray(jax.devices()).reshape(1, 2, 2, 1, 1),
            ("replica_dcn", "data", "context", "expert", "model"),
            axis_types=(AxisType.Explicit,) * 5,
        )
        with jax.set_mesh(mesh):
            # A plain gradient step keeps parameter differences proportional to gradient differences.
            optimizer = optax.sgd(0.1)
            mp = jmp.get_policy("float32")
            whole = initial_state(config, optimizer=optimizer, mp=mp, key=jax.random.key(1), ema_beta=None)
            split = initial_state(config, optimizer=optimizer, mp=mp, key=jax.random.key(1), ema_beta=None)
            tokens = (np.arange(32).reshape(4, 8) % 29 + 1).astype(np.int32)
            # Rows differ in scored tokens, so an average of microbatch means would weight them differently.
            weights = np.array([[0] * 8, [0] * 8, [1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0]], np.float32)
            segments = np.tile(np.array([0, 0, 0, 0, 1, 1, 1, 1], np.int32), (4, 1))
            sharding = NamedSharding(mesh, P(_BATCH_AXES, None))
            batch = GrugLmExample(
                jax.device_put(tokens, sharding),
                jax.device_put(weights, sharding),
                AttentionMask.causal().with_segment_ids(jax.device_put(segments, sharding)),
            )
            kwargs = dict(
                z_loss_weight=1e-4, ema_beta=None, special_token_lr_ids=(30, 31), special_token_lr_multiplier=4
            )
            whole_step = _make_train_step(optimizer, mp, **kwargs)
            split_step = _make_train_step(optimizer, mp, accumulation_steps=2, **kwargs)
            for iteration in range(2):
                whole, whole_metrics, _ = whole_step(whole, batch)
                split, split_metrics, _ = split_step(split, batch)
                assert int(whole.step) == int(split.step) == iteration + 1
                np.testing.assert_allclose(
                    split_metrics["train/loss"], whole_metrics["train/loss"], rtol=2e-5, atol=2e-6
                )
                for actual, expected in zip(jax.tree.leaves(split), jax.tree.leaves(whole), strict=True):
                    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-6)
                np.testing.assert_array_equal(
                    split_metrics["train/router/routing_counts_per_layer"],
                    whole_metrics["train/router/routing_counts_per_layer"],
                )
