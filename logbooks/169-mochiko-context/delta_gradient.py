# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Amplify the part of the global attention gradient specific to distant history.

The forward and the loss stay native. At the output of XSA, before the gate,
let G be the incoming cotangent and H its ramped late part. Late adds J_FᵀH.
Differential adds (J_F - J_R)ᵀH, where R uses the same scaled Q/K/V and
only the most recent window of each document. Audit measures both candidate
updates at the native gradient without applying either.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import partial, wraps

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard
from levanter.grug.attention import AttentionMask
from levanter.grug.grug_moe import MOE_DROPPED_ASSIGNMENTS_METRIC

from experiments.grug.moe_hero_ep import model as grug
from experiments.grug.moe_hero_ep import train as trainer

from .history_view import HISTORY_LAYERS

_NORMS = ("incoming", "ramped", "late", "recent", "differential")


class DeltaMode(StrEnum):
    AUDIT = "audit"
    DIFFERENTIAL = "differential"
    LATE = "late"


class _MarkedMask(AttentionMask):
    selected: jax.Array | None = None
    probe: jax.Array | None = None


class _TrainingAttention(eqx.Module):
    original: grug.CausalSelfAttention
    probe: jax.Array | None

    def __call__(self, x, mask, *, disable_rope, is_global, global_query_scale):
        marked = _MarkedMask(
            is_causal=mask.is_causal,
            segment_ids=mask.segment_ids,
            sliding_window=mask.sliding_window,
            fa4_bounds=mask.fa4_bounds,
            context_halo=mask.context_halo,
            selected=is_global & disable_rope,
            probe=self.probe,
        )
        return self.original(
            x, marked, disable_rope=disable_rope, is_global=is_global, global_query_scale=global_query_scale
        )


@partial(jax.custom_vjp, nondiff_argnums=(0, 1))
def _identity(rule, read, full, q, k, v, mask, selected, probe):
    return full


def _forward(rule, read, full, q, k, v, mask, selected, probe):
    return full, (q, k, v, mask, selected, probe)


def _squared(*xs):
    return sum(jnp.sum(jnp.square(x.astype(jnp.float32))) for x in xs)


def _backward(rule, read, saved, grad):
    q, k, v, mask, selected, probe = saved
    lower, valid = mask.fa4_bounds
    visible = grug._visible_full_causal_keys(lower, valid)
    excess = jnp.maximum(visible - rule.window, 0)
    weight = jnp.minimum(excess / rule.window, 1.0)[..., None, None]
    active = selected & (weight > 0)
    scaled = jnp.where(active, (grad.astype(jnp.float32) * (1.0 + weight)).astype(grad.dtype), grad)
    # In BF16 the increment can round away. Subtract exactly the increment
    # represented on the full branch when sending it through the recent one.
    h = jnp.where(active, scaled - grad, 0)

    def pullback(bounds):
        _, vjp = jax.vjp(lambda a, b, c: read(a, b, c, bounds), q, k, v)
        return vjp(h)

    def recent():
        return pullback(mask.with_fa4_bounds(lower + excess, valid))

    if rule.mode == DeltaMode.AUDIT:
        # The scan returns these five scalars as gradients of a separate input.
        # Consuming them in the trainer keeps both VJPs live at zero strength.
        def measure():
            full = pullback(mask)
            short = recent()
            delta = [a.astype(jnp.float32) - b.astype(jnp.float32) for a, b in zip(full, short, strict=True)]
            return reshard(
                jnp.stack([_squared(grad), _squared(h), _squared(*full), _squared(*short), _squared(*delta)]), P()
            )

        stats = jax.lax.cond(selected, measure, lambda: jnp.zeros_like(probe))
        return grad, None, None, None, None, None, stats

    if rule.mode == DeltaMode.LATE:
        return scaled, None, None, None, None, None, None

    dq, dk, dv = jax.lax.cond(selected, recent, lambda: jax.tree.map(jnp.zeros_like, (q, k, v)))
    return scaled, -dq, -dk, -dv, None, None, None


_identity.defvjp(_forward, _backward)


@dataclass(frozen=True)
class DeltaGradient:
    """Training-only rule for every global NoPE layer, including the last."""

    mode: DeltaMode
    window: int = 65_536
    strength: float = field(init=False)

    def __post_init__(self):
        if not isinstance(self.mode, DeltaMode) or self.window <= 0:
            raise ValueError("Expected a delta gradient mode and positive window")
        object.__setattr__(self, "strength", 0.0 if self.mode == DeltaMode.AUDIT else 1.0)

    @classmethod
    def for_model(cls, size: str, mode: DeltaMode, config: grug.GrugModelConfig):
        """Check the registered direct 262K training architecture."""
        rule = cls(mode)
        if size not in HISTORY_LAYERS or config.num_layers != HISTORY_LAYERS[size][1]:
            raise ValueError("--delta-gradient supports d1024, d1536 and d2048")
        if config.max_seq_len != 4 * rule.window or not config.report_capacity_overflow:
            raise ValueError("Delta gradients require 262K packs with capacity accounting")
        if config.history_gradient is not None or config.query_gate is not None:
            raise ValueError("Delta gradients require the native attention path")
        return rule

    def __call__(self, model, hidden, tokens, loss_weight, mask):
        raise RuntimeError("Delta gradients require the dedicated training worker")

    @contextmanager
    def patch(self) -> Iterator[None]:
        """Scope the extra backward to training batches carrying this exact rule."""
        native_step = trainer._loss_and_grads
        native_attention = grug._exclusive_attention

        @wraps(native_attention)
        def attention(cfg, residual_seq_axis, q, k, v, mask):
            if not isinstance(mask, _MarkedMask) or q.shape[1] <= self.window:
                return native_attention(cfg, residual_seq_axis, q, k, v, mask)
            read = partial(native_attention, cfg, residual_seq_axis)
            bounds = replace(mask, selected=None, probe=None)
            full = read(q, k, v, bounds)
            return _identity(self, read, full, q, k, v, bounds, mask.selected, mask.probe)

        @wraps(native_step)
        def step(params, batch, mp, z_loss, auxiliary_loss=None):
            if auxiliary_loss != self:
                return native_step(params, batch, mp, z_loss, auxiliary_loss)

            def loss(model, probes):
                # Add the FP32 probes after the compute cast and before the scan.
                marked = eqx.tree_at(
                    lambda m: m.stacked_blocks.stacked.attn,
                    mp.cast_to_compute(model),
                    replace_fn=lambda attn: _TrainingAttention(attn, probes),
                )
                return marked.next_token_loss(
                    batch.tokens,
                    batch.loss_weight,
                    mask=batch.attn_mask,
                    logsumexp_weight=z_loss,
                    return_router_metrics=True,
                )

            probes = None
            if self.mode == DeltaMode.AUDIT:
                probes = reshard(jnp.zeros((params.config.num_layers, len(_NORMS)), jnp.float32), P())
            (value, metrics), (grads, stats) = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(params, probes)
            metrics["train/aux_loss"] = reshard(jnp.zeros((), jnp.float32), P())
            metrics["train/aux/delta_max_drops"] = reshard(jnp.max(metrics[MOE_DROPPED_ASSIGNMENTS_METRIC]), P())
            if stats is not None:
                for name, norm in zip(_NORMS, jnp.sqrt(jnp.sum(stats, axis=0)), strict=True):
                    metrics[f"train/aux/delta_{name}_norm"] = reshard(norm, P())
            return (value, metrics), grads

        jax.clear_caches()
        trainer._loss_and_grads = step
        grug._exclusive_attention = attention
        try:
            yield
        finally:
            grug._exclusive_attention = native_attention
            trainer._loss_and_grads = native_step
            jax.clear_caches()
