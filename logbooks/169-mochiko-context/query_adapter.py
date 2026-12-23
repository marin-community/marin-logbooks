# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit the last global queries of a frozen, dropless Mochiko checkpoint.

Use a native scorer with its usual QK and log scaling, on its single-host
evaluation mesh. Keep the original model for training. Pass the separate
adapter to adapted_model for teacher-forced inference. The checkpoint stays
immutable and optimizer state contains only the small FP32 adapter arrays.
"""

from typing import Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from levanter.grug.attention import AttentionMask, align_kv_heads, attention, fa4_cute_segment_bounds
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss

from experiments.grug.moe_hero_ep.model import (
    _BATCH_AXES as BATCH_AXES,
)
from experiments.grug.moe_hero_ep.model import (
    CausalSelfAttention,
    GrugModelConfig,
    Transformer,
    _batch_reshard,
    _embedding_gather,
    _global_query_scale,
    _long_layer_schedule,
    _partition_spec_of,
    _visible_full_causal_keys,
    rms_norm,
)

RAMP_FLOOR = 16_384

RANK = 8
CE_BLOCK = 1024


class Rank8(NamedTuple):
    down: jax.Array
    up: jax.Array


class HeadScale(NamedTuple):
    log_scale: jax.Array


type QueryParams = Rank8 | HeadScale


def init_adapter(cfg: GrugModelConfig, *, kind: Literal["rank8", "scale"], seed: int) -> QueryParams:
    """Initialize a zero change on the current evaluation mesh."""
    if kind == "scale":
        return HeadScale(reshard(jnp.zeros(cfg.num_heads, jnp.float32), P()))
    if kind != "rank8":
        raise ValueError(f"Unknown adapter kind {kind}")
    down = jax.random.normal(jax.random.key(seed), (cfg.hidden_dim, RANK), dtype=jnp.float32)
    up = jnp.zeros((RANK, cfg.num_heads * cfg.inferred_head_dim), jnp.float32)
    return Rank8(reshard(down / cfg.hidden_dim**0.5, P()), reshard(up, P()))


class _LastAttention(eqx.Module):
    """Final NoPE branch of moe_hero_ep.model.CausalSelfAttention on the native CP1 mesh."""

    layer: CausalSelfAttention
    params: QueryParams
    gate: jax.Array

    def __call__(self, x, mask: AttentionMask, *, disable_rope, is_global, global_query_scale):
        assert disable_rope and is_global
        layer = self.layer
        cfg = layer.cfg
        dim = cfg.inferred_head_dim
        q = jnp.einsum("bsh,hd->bsd", x, layer.w_q)
        if isinstance(self.params, Rank8):
            # A direction change must precede Q normalization. Use FP32 for the low-rank residual.
            low = jnp.einsum("bsh,hr->bsr", x, self.params.down)
            delta = jnp.einsum("bsr,rd->bsd", low, self.params.up)
            q = (q + self.gate[..., None] * delta).astype(q.dtype)
        q = rms_norm(q.reshape(*q.shape[:2], cfg.num_heads, dim))
        q = q * cfg.qk_mult
        if cfg.qk_mult_long_scale != 1:
            q = q * cfg.qk_mult_long_scale
        if global_query_scale is not None:
            q = q * global_query_scale[..., None, None].astype(q.dtype)
        if isinstance(self.params, HeadScale):
            scale = jnp.exp(self.gate[..., None] * self.params.log_scale)
            q = (q * scale[..., None]).astype(q.dtype)

        # Mochiko stores enough KV heads for local layers. Its global layers take
        # just the first heads and repeat them back to the same physical layout.
        def global_kv(projected):
            heads = projected.reshape(*projected.shape[:2], cfg.stored_kv_heads, dim)
            if cfg.global_kv_heads is None:
                return heads
            spec = P(BATCH_AXES, None, None, None)
            heads = reshard(heads, spec)[:, :, : cfg.global_kv_heads]
            return reshard(align_kv_heads(heads, num_q_heads=cfg.stored_kv_heads), spec)

        k = jnp.einsum("bsh,hd->bsd", x, layer.w_k)
        if layer.sconv_k is not None:
            k = layer.sconv_k(k, mask.segment_ids[0] if mask.segment_ids is not None else None)
        k = rms_norm(global_kv(k))
        v = global_kv(jnp.einsum("bsh,hd->bsd", x, layer.w_v))
        y = attention(
            q, k, v, mask, implementation=cfg.attention_implementation, context_layout=cfg.attention_context_layout
        )
        # Exclusive self-attention and output gating follow the frozen block.
        v = reshard(
            align_kv_heads(v, num_q_heads=cfg.num_heads), _partition_spec_of(y) or P(BATCH_AXES, None, None, "model")
        )
        dot = jnp.sum(y * v, axis=-1, keepdims=True)
        y = y - dot / (jnp.sum(v * v, axis=-1, keepdims=True) + 1e-6) * v
        y = (2 * jax.nn.sigmoid(jnp.einsum("bsd,dn->bsn", x, layer.attn_gate)))[..., None] * y
        y = jnp.reshape(y, (*x.shape[:2], cfg.num_heads * dim), out_sharding=P(BATCH_AXES, None, "model"))
        return jnp.einsum("bsh,hd->bsd", y, layer.w_o, out_sharding=P(BATCH_AXES, None, None))


class _LastInputs(NamedTuple):
    hidden: jax.Array
    mask: AttentionMask
    visible: jax.Array
    query_scale: jax.Array | None


def _check_model(model: Transformer) -> None:
    mesh = get_abstract_mesh()
    if mesh.shape["context"] != 1 or mesh.shape["model"] != 1:
        raise ValueError("Use the native batch-only evaluation mesh")
    if not isinstance(model.stacked_blocks.stacked.attn, CausalSelfAttention):
        raise ValueError("Use the original checkpoint without depth or uniform ramps")
    if model.config.moe_implementation not in ("sonic", "scatter") or model.config.expert_chunks != 1:
        raise ValueError("Use the dropless evaluation backend with one expert chunk")


def _frozen_prefix(model: Transformer, tokens: jax.Array, segments: jax.Array) -> _LastInputs:
    """Run through the penultimate block once, preserving the full model's global-layer schedule."""
    _check_model(model)
    cfg = model.config
    mask = AttentionMask.causal().with_segment_ids(_batch_reshard(segments))
    batch, length = tokens.shape
    lower, valid = fa4_cute_segment_bounds(mask, batch_size=batch, seq_len=length, sliding_window=None)
    short, _ = fa4_cute_segment_bounds(mask, batch_size=batch, seq_len=length, sliding_window=cfg.sliding_window)
    lower, short, valid = (reshard(x, P(BATCH_AXES, None)) for x in (lower, short, valid))
    scale = _global_query_scale(cfg, lower, valid)
    schedule = _long_layer_schedule(cfg.num_layers, cfg.global_every)

    def run_block(index, hidden):
        use_global = schedule[index]
        layer_mask = mask.for_layer(lower, short, valid, window=cfg.sliding_window, use_global=use_global)
        layer = model.stacked_blocks.get_layer(index)
        return layer(hidden, layer_mask, use_global, use_global, scale)[0]

    hidden = model.embed_gated_norm(model.embed_norm(_embedding_gather(model.token_embed, tokens)))
    hidden = jax.lax.fori_loop(0, cfg.num_layers - 1, run_block, hidden)
    return _LastInputs(
        jax.lax.stop_gradient(hidden),
        mask.with_fa4_bounds(lower, valid),
        _visible_full_causal_keys(lower, valid),
        scale,
    )


def _progress(visible: jax.Array, floor: int) -> jax.Array:
    return jnp.clip(0.5 * jnp.log2(visible.astype(jnp.float32) / floor), 0.0, 1.0)


def _finish(model: Transformer, params: QueryParams, inputs: _LastInputs, floor: int) -> jax.Array:
    progress = _progress(inputs.visible, floor)
    last = model.stacked_blocks.get_layer(-1)
    last = eqx.tree_at(lambda block: block.attn, last, _LastAttention(last.attn, params, progress))
    hidden, _ = last(
        inputs.hidden, inputs.mask, disable_rope=True, is_global=True, global_query_scale=inputs.query_scale
    )
    return model.final_gated_norm(model.final_norm(hidden))


class _ScoringAttention(eqx.Module):
    """Keep the native layer scan intact so the last residual and norm retain BF16 rounding."""

    original: CausalSelfAttention
    params: QueryParams
    final: jax.Array
    floor: int = eqx.field(static=True)

    def __call__(self, x, mask: AttentionMask, *, disable_rope, is_global, global_query_scale):
        def last():
            assert mask.fa4_bounds is not None
            gate = _progress(_visible_full_causal_keys(*mask.fa4_bounds), self.floor)
            layer = _LastAttention(self.original, self.params, gate)
            return layer(x, mask, disable_rope=True, is_global=True, global_query_scale=global_query_scale)

        def earlier():
            return self.original(
                x, mask, disable_rope=disable_rope, is_global=is_global, global_query_scale=global_query_scale
            )

        return jax.lax.cond(self.final, last, earlier)


class AdaptedModel(eqx.Module):
    """Frozen model plus query parameters for native teacher-forced scoring."""

    base: Transformer
    params: QueryParams
    floor: int = eqx.field(static=True)

    @property
    def config(self) -> GrugModelConfig:
        return self.base.config

    @property
    def output_proj(self) -> jax.Array:
        return self.base.output_proj

    def __call__(self, tokens: jax.Array, mask: AttentionMask | None = None):
        if tokens.shape[1] <= self.floor:
            return self.base(tokens, mask)
        _check_model(self.base)
        depth = self.config.num_layers
        # Grug scans every array leaf along its leading layer axis.
        stacked = jax.tree.map(lambda x: jnp.broadcast_to(x, (depth, *x.shape)), self.params)
        final = jnp.arange(depth) == depth - 1
        scoring = eqx.tree_at(
            lambda model: model.stacked_blocks.stacked.attn,
            self.base,
            _ScoringAttention(self.base.stacked_blocks.stacked.attn, stacked, final, self.floor),
        )
        return scoring(tokens, mask)


def adapted_model(model: Transformer, params: QueryParams, *, floor: int = RAMP_FLOOR) -> AdaptedModel:
    """Attach a separate trained adapter to the native scorer for evaluation."""
    return AdaptedModel(model, params, floor)


@eqx.filter_jit
def train_step(
    model: Transformer,
    params: QueryParams,
    state: optax.OptState,
    optimizer: optax.GradientTransformation,
    tokens: jax.Array,
    segment_ids: jax.Array,
    loss_weight: jax.Array,
    *,
    floor: int = RAMP_FLOOR,
):
    """Take one weighted next-token step on valid predictors beyond the protected context.

    Inputs are [batch, sequence] on the native scorer's batch sharding. Use contiguous
    document IDs, -1 for padding, and predictor-aligned Grug loss weights. A batch
    without eligible targets leaves the adapter and optimizer state unchanged.
    """
    if tokens.shape != segment_ids.shape or tokens.shape != loss_weight.shape or tokens.ndim != 2:
        raise ValueError("Expected matching [batch, sequence] inputs")
    if tokens.shape[1] <= floor + 1:
        zero = jnp.zeros((), jnp.float32)
        return params, state, {"loss": zero, "weight": zero, "grad_norm": zero}
    inputs = _frozen_prefix(model, tokens, segment_ids)
    same = segment_ids[:, floor:-1] == segment_ids[:, floor + 1 :]
    active = same & (inputs.visible[:, floor:-1] > floor)
    weights = jnp.where(active, loss_weight[:, floor:-1].astype(jnp.float32), 0.0)
    total = jnp.sum(weights)

    def objective(adapter):
        hidden = _finish(model, adapter, inputs, floor)
        return fused_linear_softmax_cross_entropy_loss(
            hidden[:, floor:-1],
            model.output_proj,
            tokens[:, floor + 1 :],
            weight=weights,
            reduction="mean",
            grad_in_forward_token_block_size=CE_BLOCK,
        )

    loss, grads = jax.value_and_grad(objective)(params)
    updates, next_state = optimizer.update(grads, state, params)
    next_params = optax.apply_updates(params, updates)
    # Adam moments can move parameters even on an empty batch.
    params, state = jax.tree.map(
        lambda new, old: jnp.where(total > 0, new, old), (next_params, next_state), (params, state)
    )
    return params, state, {"loss": loss, "weight": total, "grad_norm": optax.global_norm(grads)}
