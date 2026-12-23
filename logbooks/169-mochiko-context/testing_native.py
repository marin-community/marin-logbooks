# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Small native models and deliberate faults for CPU causality tests."""

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.sharding import compact_grug_mesh

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer

from .native import BATCH_AXES, COMPUTE_POLICY, NativeScorer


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


class TinyScorer(NativeScorer):
    """Run the real native scoring path on generated weights without loading a GPU checkpoint."""

    def __init__(self):
        self.mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
        self.sharding = NamedSharding(self.mesh, P(BATCH_AXES, None))
        with jax.set_mesh(self.mesh):
            self.model = COMPUTE_POLICY.cast_to_compute(Transformer.init(small_model(), key=jax.random.key(772)))
        self.query_params = None


SHORT_GUARD = 3


class LeakedSuccessor(TinyScorer):
    """Contaminate only the last observed count. Its predictor and every earlier hidden state stay intact."""

    def __init__(self, source: str):
        super().__init__()
        self.source = source

    def _inputs(self, tokens, positions, targets):
        changed = tokens.copy()
        p = int(positions[0, 0])
        changed[:, p - SHORT_GUARD] = targets[:, 0] if self.source == "labels" else tokens[:, p + 1]
        return super()._inputs(changed, positions, targets)
