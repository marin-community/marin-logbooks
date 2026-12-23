# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.checkpoint import save_checkpoint
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer, apply_qb_betas

from .native import BATCH_AXES, COMPUTE_POLICY, _restore, target_logprobs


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


@pytest.mark.multidevice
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
