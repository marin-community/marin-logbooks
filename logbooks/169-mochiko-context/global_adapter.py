# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit diagonal gains on the projected global attention outputs of a frozen Mochiko model.

Each global block has one FP32 gain per residual channel, initially zero.
The added branch is output * gain * clip(log4(document keys / 16384), 0, 1).
It follows exclusive self-attention, gating and the output projection, before
the branch's optional causal short convolution. The original rematerialized
layer scan is used for both fitting and evaluation.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard
from levanter.grug.attention import AttentionMask, fa4_cute_segment_bounds
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss

from experiments.grug.moe_hero_ep.model import (
    CausalSelfAttention,
    GrugModelConfig,
    Transformer,
    _batch_reshard,
    _visible_full_causal_keys,
)

from .query_adapter import BATCH_AXES, CE_BLOCK, RAMP_FLOOR, _check_model, _progress


def gain_shape(cfg: GrugModelConfig) -> tuple[int, int]:
    """The final layer is always global, including an incomplete last group."""
    return (cfg.num_layers + cfg.global_every - 1) // cfg.global_every, cfg.hidden_dim


def init_gains(cfg: GrugModelConfig) -> jax.Array:
    """Initialize a zero intervention on the active evaluation mesh."""
    return reshard(jnp.zeros(gain_shape(cfg), dtype=jnp.float32), P())


def apply_gain(output: jax.Array, gain: jax.Array, visible: jax.Array, is_global, floor: int) -> jax.Array:
    """Add the ramped residual in FP32 and keep protected outputs unchanged."""
    delta = output.astype(jnp.float32) * gain * _progress(visible, floor)[..., None]
    active = is_global & (visible > floor)
    return jnp.where(active[..., None], (output + delta).astype(output.dtype), output)


class _GlobalAttention(eqx.Module):
    original: CausalSelfAttention
    gain: jax.Array
    floor: int = eqx.field(static=True)

    def __call__(self, x, mask: AttentionMask, *, disable_rope, is_global, global_query_scale):
        output = self.original(
            x, mask, disable_rope=disable_rope, is_global=is_global, global_query_scale=global_query_scale
        )
        if x.shape[1] <= self.floor:
            return output
        assert mask.fa4_bounds is not None
        visible = _visible_full_causal_keys(*mask.fa4_bounds)
        return apply_gain(output, self.gain, visible, is_global, self.floor)


def adapted_model(model: Transformer, gains: jax.Array, *, floor: int = RAMP_FLOOR) -> Transformer:
    """Attach the gains without changing the original weights or layer schedule."""
    _check_model(model)
    cfg = model.config
    if gains.shape != gain_shape(cfg) or gains.dtype != jnp.float32 or floor < 1:
        raise ValueError(f"Expected FP32 global gains of shape {gain_shape(cfg)} and a positive floor")
    # Every leaf of the native scan has a depth axis. Local layers ignore the
    # corresponding gain even when their sliding window exceeds the floor.
    stacked = jnp.repeat(gains, cfg.global_every, axis=0)[: cfg.num_layers]
    return eqx.tree_at(
        lambda m: m.stacked_blocks.stacked.attn,
        model,
        replace_fn=lambda original: _GlobalAttention(original, stacked, floor),
    )


@eqx.filter_jit
def train_step(
    model: Transformer,
    gains: jax.Array,
    state: optax.OptState,
    optimizer: optax.GradientTransformation,
    tokens: jax.Array,
    segment_ids: jax.Array,
    loss_weight: jax.Array,
    *,
    floor: int = RAMP_FLOOR,
):
    """Update only the gains on predictor-aligned weighted, same-document next-token CE.

    Arrays are [batch, sequence] with contiguous document IDs and negative padding.
    Calls without an eligible predictor preserve all optimizer moments.
    """
    if tokens.ndim != 2 or tokens.shape != segment_ids.shape or tokens.shape != loss_weight.shape:
        raise ValueError("Expected matching [batch, sequence] inputs")
    if tokens.shape[1] <= floor + 1:
        zero = jnp.zeros((), jnp.float32)
        return gains, state, {"loss": zero, "weight": zero, "grad_norm": zero}
    mask = AttentionMask.causal().with_segment_ids(_batch_reshard(segment_ids))
    lower, valid = fa4_cute_segment_bounds(
        mask, batch_size=tokens.shape[0], seq_len=tokens.shape[1], sliding_window=None
    )
    visible = _visible_full_causal_keys(reshard(lower, P(BATCH_AXES, None)), reshard(valid, P(BATCH_AXES, None)))
    same = segment_ids[:, floor:-1] == segment_ids[:, floor + 1 :]
    weights = jnp.where(same & (visible[:, floor:-1] > floor), loss_weight[:, floor:-1].astype(jnp.float32), 0.0)
    total = weights.sum()

    def objective(params):
        hidden, _ = adapted_model(model, params, floor=floor)(tokens, mask)
        return fused_linear_softmax_cross_entropy_loss(
            hidden[:, floor:-1],
            model.output_proj,
            tokens[:, floor + 1 :],
            weight=weights,
            reduction="mean",
            grad_in_forward_token_block_size=CE_BLOCK,
        )

    loss, grad = jax.value_and_grad(objective)(gains)
    updates, next_state = optimizer.update(grad, state, gains)
    learned = optax.apply_updates(gains, updates)
    gains, state = jax.tree.map(lambda new, old: jnp.where(total > 0, new, old), (learned, next_state), (gains, state))
    return gains, state, {"loss": loss, "weight": total, "grad_norm": optax.global_norm(grad)}
