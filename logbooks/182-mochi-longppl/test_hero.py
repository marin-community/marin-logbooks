# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from importlib import import_module

import equinox as eqx
import jax
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep.model import Transformer
from experiments.grug.moe_hero_ep.train import _move_tree_to_eval_mesh, expert_collapsed_eval_mesh

from .hero import Scorer, native

small_model = import_module("logbooks.169-mochiko-context.testing_native").small_model


def test_distributed_scores_match_full_causal_logits():
    """Check selected predictor positions straddling both context shards, including a padded row."""
    with use_cpu_devices(4):
        train = compact_grug_mesh(expert_axis_size=2, context_axis_size=2, replica_axis_size=1)
        with jax.set_mesh(train):
            model = Transformer.init(small_model(), key=jax.random.key(21))
        mesh = expert_collapsed_eval_mesh(train)
        with jax.set_mesh(mesh):
            scorer = Scorer(_move_tree_to_eval_mesh(model, train), mesh)
            tokens = np.arange(64, dtype=np.int32).reshape((4, 16))
            tokens[-1] = 0
            positions = np.array([[0, 7, 9], [4, 8, 10], [1, 12, 14], [0, 0, 0]], dtype=np.int32)
            rows = np.arange(len(tokens))[:, None]
            labels = tokens[rows, positions + 1]
            actual = scorer.score(tokens, positions, labels)
            sharding = NamedSharding(mesh, P(native.BATCH_AXES, None))
            logits = eqx.filter_jit(Transformer.logits)(scorer.model, jax.device_put(tokens, sharding))
            expected = np.asarray(jax.nn.log_softmax(logits.astype(np.float32)))[rows, positions, labels]
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
