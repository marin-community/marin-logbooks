# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices
from scipy.special import logsumexp, softmax

from experiments.grug.moe_hero_ep.model import _BATCH_AXES

from .cue_attention import cue_loss
from .cue_targets import CueBatch, sample_cues


def _dense_reference(q, k, sample, groups, offset):
    """Enumerate native grouped attention scores and differentiate CE in float64."""
    batch, length, heads, dim = q.shape
    q, k = np.asarray(q, dtype=np.float64), np.asarray(k, dtype=np.float64)
    repeat = heads // k.shape[2]
    dense = np.einsum("bthd,bshd->bths", q, np.repeat(k, repeat, axis=2)) / math.sqrt(dim)
    dq, dk = np.zeros_like(q), np.zeros_like(k)
    ce = correct = margin = 0.0
    for b, n in zip(*np.nonzero(sample.weights), strict=True):
        i, keys = sample.positions[b, n], sample.keys[b, n] + offset
        w = float(sample.weights[b, n]) / float(groups)
        for h in range(0, heads, heads // groups):
            scores = dense[b, i, h, keys]
            ce += w * (logsumexp(scores) - scores[0])
            correct += w * (np.argmax(scores) == 0)
            margin += w * (scores[0] - logsumexp(scores[1:]) + math.log(len(keys) - 1))
            diff = softmax(scores)
            diff[0] -= 1
            diff *= w / (batch * length * math.sqrt(dim))
            dq[b, i, h] += diff @ k[b, keys, h // repeat]
            np.add.at(dk[b, :, h // repeat], keys, diff[:, None] * q[b, i, h])
    mass = float(sample.weights.sum())
    return {
        "loss": ce / (batch * length),
        "cue_ce": ce / mass,
        "cue_mass": mass,
        "cue_eligible": sample.eligible.sum(),
        "cue_accuracy": correct / mass,
        "cue_margin": margin / mass,
    }, (dq, dk)


def _inputs(heads, stored, groups):
    rng = np.random.default_rng(169)
    q = rng.normal(size=(8, 64, heads, 8)).astype(np.float32)
    k = rng.normal(size=(8, 64, groups, 8)).astype(np.float32)
    positions = np.tile(np.array([47, 55, 61, 0], np.int32), (8, 1))
    # Reuse keys across predictors and include shard boundaries. Shifting
    # every key by one changes the owning CP rank of multiple candidates.
    keys = np.asarray([[rng.permutation(32) for _ in range(4)] for _ in range(8)], np.int32)
    weights = np.tile(np.array([0.25, 1.0, 1.75, 0], np.float32), (8, 1))
    weights[0] = 0
    positions[weights == 0] = 0
    keys[weights == 0] = 0
    eligible = np.array([0, 5, 7, 3, 9, 6, 3, 5], np.int32)
    return q, np.repeat(k, stored // groups, axis=2), CueBatch(positions, keys, weights, eligible)


def _run(q, k, sample, groups, offset):
    def objective(queries, keys, batch):
        metrics = cue_loss(queries, keys, batch, offset=offset, groups=groups)
        return metrics["loss"], metrics

    (_, metrics), grads = jax.jit(jax.value_and_grad(objective, argnums=(0, 1), has_aux=True))(q, k, sample)
    return jax.device_get((metrics, grads))


@pytest.mark.multidevice
@pytest.mark.timeout(240)
def test_grouped_metrics_and_gradients_match_dense_with_context_shards():
    with use_cpu_devices(8):
        for cp, heads, stored, groups in ((1, 12, 3, 1), (4, 16, 4, 2), (8, 8, 2, 1)):
            q, k, sample = _inputs(heads, stored, groups)
            mesh = compact_grug_mesh(expert_axis_size=8 // cp, context_axis_size=cp, replica_axis_size=1)
            seq = "context" if cp > 1 else None
            with jax.set_mesh(mesh):
                queries = jax.device_put(q, NamedSharding(mesh, P(_BATCH_AXES, seq, "model", None)))
                keys = jax.device_put(k, NamedSharding(mesh, P(_BATCH_AXES, seq, None, None)))
                batch = jax.device_put(sample, NamedSharding(mesh, P(_BATCH_AXES)))
                for offset in (0, 1):
                    expected, grads = _dense_reference(q, k, sample, groups, offset)
                    actual, actual_grads = _run(queries, keys, batch, groups, offset)
                    assert actual.keys() == expected.keys()
                    for key, value in actual.items():
                        np.testing.assert_allclose(value, expected[key], rtol=3e-6, atol=2e-7, err_msg=key)
                    for got, want in zip(actual_grads, grads, strict=True):
                        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-9)


def test_bfloat16_sampling_and_empty_batch():
    tokens = jnp.arange(80)[None, :]
    weights = jnp.ones_like(tokens, dtype=jnp.float32)
    rng = np.random.default_rng(170)
    q = jnp.asarray(rng.normal(size=(1, 80, 8, 8)), jnp.bfloat16)
    k = jnp.asarray(rng.normal(size=(1, 80, 2, 8)), jnp.bfloat16)

    def sample(ids):
        return sample_cues(ids, weights, jnp.zeros_like(ids), weights > 0, count=4, guard=8, negatives=7)

    repeated = sample(tokens.at[:, 64:68].set(tokens[:, 22:26]))
    assert repeated.eligible.item() == 1
    metrics, gradients = _run(q, k, repeated, groups=2, offset=0)
    expected, grads = _dense_reference(q, k, jax.device_get(repeated), groups=2, offset=0)
    for key, value in metrics.items():
        np.testing.assert_allclose(value, expected[key], rtol=3e-6, atol=2e-7, err_msg=key)
    for got, want in zip(gradients, grads, strict=True):
        np.testing.assert_array_equal(got, want.astype(got.dtype))

    empty, gradients = _run(q, k, sample(tokens), groups=2, offset=1)
    for value in (*empty.values(), *gradients):
        np.testing.assert_array_equal(value, np.zeros_like(value))
