# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sparse training supervision of global Mochiko attention scores.

Q and K are the native tensors immediately before exclusive attention.
The key convolution, normalization, long-query multiplier and contiguous
expansion of logical KV groups have already run. Offset one shifts every
candidate, including negatives, for the adjacent-key control.
"""

import math

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard

from experiments.grug.moe_hero_ep.model import _BATCH_AXES

from .cue_targets import CueBatch


def _gather(x: jax.Array, positions: jax.Array, groups: int, start: jax.Array | int) -> jax.Array:
    """Select the first head per logical group, returning zero for positions owned elsewhere."""
    rows = jnp.arange(x.shape[0]).reshape((x.shape[0],) + (1,) * positions.ndim)
    heads = jnp.arange(groups) * (x.shape[2] // groups)
    local = positions - start
    owned = (local >= 0) & (local < x.shape[1])
    values = x[rows, jnp.clip(local, 0, x.shape[1] - 1)[..., None], heads]
    return jnp.where(owned[..., None, None], values, 0)


def cue_loss(q: jax.Array, k: jax.Array, sample: CueBatch, *, offset: int, groups: int) -> dict[str, jax.Array]:
    """Compute weighted sampled-key CE and diagnostics for one global layer.

    Use global row positions and one ground-truth key in column zero.
    The sampler ensures both offsets are causal and in the same document.
    Divide loss by all batch tokens, including padding, and metrics by the
    sum of sampled weights. Only loss contributes to training gradients.
    """
    mesh = get_abstract_mesh()
    cp = 1 if mesh.empty else mesh.shape["context"]
    if cp not in (1, 4, 8) or (not mesh.empty and mesh.shape["model"] != 1):
        raise ValueError("Cue loss requires model axis 1 and context axis 1, 4 or 8")
    batch, length, heads, dim = q.shape
    if (
        offset not in (0, 1)
        or k.shape[:2] != (batch, length)
        or k.shape[-1] != dim
        or groups <= 0
        or heads % groups
        or k.shape[2] % groups
        or sample.positions.shape != sample.weights.shape
        or sample.positions.shape[0] != batch
        or sample.keys.shape[:2] != sample.positions.shape
        or sample.keys.shape[-1] < 2
        or sample.eligible.shape != (batch,)
    ):
        raise ValueError("Incompatible cue sample, offset or logical KV grouping")

    def scores(queries, keys, positions, candidates):
        start = 0 if cp == 1 else jax.lax.axis_index("context") * queries.shape[1]
        selected = _gather(queries, positions, groups, start)
        if cp > 1:
            selected = jax.lax.psum(selected, "context")
        # Each key contributes on one shard. Exchange only sparse queries
        # and their logits, keeping the sampled K vectors local.
        selected_k = _gather(keys, candidates + offset, groups, start)
        logits = jnp.einsum(
            "bngd,bncgd->bngc",
            selected.astype(jnp.float32),
            selected_k.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        return jax.lax.psum(logits, "context") if cp > 1 else logits

    if mesh.empty:
        logits = scores(q, k, sample.positions, sample.keys)
    else:
        rows = P(_BATCH_AXES)
        seq = P(_BATCH_AXES, "context" if cp > 1 else None)
        logits = jax.shard_map(scores, mesh=mesh, in_specs=(seq, seq, rows, rows), out_specs=rows)(
            reshard(q, seq), reshard(k, seq), sample.positions, sample.keys
        )
    logits = logits / math.sqrt(dim)
    weights = sample.weights.astype(jnp.float32)
    mass = weights.sum()
    denominator = jnp.where(mass > 0, mass, 1.0)

    def total(x):
        return jnp.sum(weights * jnp.mean(x, axis=-1))

    positive = logits[..., 0]
    nats = total(jax.nn.logsumexp(logits, axis=-1) - positive)
    negatives = jax.nn.logsumexp(logits[..., 1:], axis=-1) - math.log(logits.shape[-1] - 1)
    metrics = {
        "cue_ce": nats / denominator,
        "cue_mass": mass,
        "cue_accuracy": total(jnp.argmax(logits, axis=-1) == 0) / denominator,
        "cue_margin": total(positive - negatives) / denominator,
        "cue_eligible": jnp.sum(sample.eligible, dtype=jnp.float32),
    }
    return {"loss": nats / (batch * length), **jax.lax.stop_gradient(metrics)}
