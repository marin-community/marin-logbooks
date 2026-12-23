# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.sharding import compact_grug_mesh

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer

from .native import BATCH_AXES, target_logprobs


def test_target_logprobs_match_full_causal_logits():
    config = GrugModelConfig(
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
