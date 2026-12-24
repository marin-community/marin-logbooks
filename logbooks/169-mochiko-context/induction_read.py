# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Add an induction read to Mochiko's global NoPE layers at long contexts.

Use InductionRead(lag=1) or the matched lag=2 control. For inference pass
rule.apply(model) to the usual scorer and include rule.metadata() on each row.
For training, enter rule.patch() on each worker before compiling the native
step. Use an isolated worker per rule and bind the rule to the run identity.
The checkpoint has the ordinary model tree. Reapply the rule on restore.

Each logical global KV head matches the current pre-convolution K projection
to K at j-lag and reads V at j. Both arms exclude the first two value slots
of every document. The query sees only j <= i. Use the original XSA, head
gates and output projection. Since mixing is scalar per token, mix the two
projected outputs in FP32 immediately before the branch's short convolution.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import wraps

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard
from levanter.grug.attention import AttentionMask, align_kv_heads
from levanter.kernels.triton.short_conv import short_conv

from experiments.grug.moe_hero_ep.model import (
    _BATCH_AXES as BATCH_AXES,
)
from experiments.grug.moe_hero_ep.model import (
    CausalSelfAttention,
    Transformer,
    _exclusive_attention,
    _sequence_axis_of,
    _visible_full_causal_keys,
    rms_norm,
)
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

from .query_adapter import _progress

SKIP_KEYS = 2
QUERY_SCALE = 2.0
WEIGHT = 0.125


@dataclass(frozen=True)
class InductionRead:
    lag: int
    floor: int = 65_536

    def __post_init__(self):
        if self.lag not in (1, 2) or self.floor < SKIP_KEYS:
            raise ValueError("Use lag 1 or 2 and a floor of at least two tokens")

    def metadata(self) -> dict:
        """Bind native and exchanged scores to the same induction rule."""
        rule = dict(
            induction_rule="global-preconv-key-xsa-log4-v1",
            induction_lag=self.lag,
            induction_floor=self.floor,
            induction_weight=WEIGHT,
            induction_query_scale=QUERY_SCALE,
            induction_skip_keys=SKIP_KEYS,
        )
        return dict(**rule, adapter_sha256=digest(rule))

    def apply(self, model: Transformer) -> Transformer:
        """Wrap the attention inside the native layer scan, sharing all weights."""
        if not isinstance(model.stacked_blocks.stacked.attn, CausalSelfAttention):
            raise ValueError("Induction needs unwrapped native attention")
        return eqx.tree_at(
            lambda m: m.stacked_blocks.stacked.attn,
            model,
            replace_fn=lambda layer: _InductionAttention(layer, self),
        )

    @contextmanager
    def patch(self) -> Iterator[None]:
        """Wrap only the forward call in an isolated training worker, keeping optimizer paths intact."""
        native = Transformer.__call__

        @wraps(native)
        def forward(model, *args, **kwargs):
            return native(self.apply(model), *args, **kwargs)

        # The external trainer JIT sees the unchanged model tree. Retrace on
        # both transitions so even a reused function cannot keep the old rule.
        jax.clear_caches()
        Transformer.__call__ = forward
        try:
            yield
        finally:
            Transformer.__call__ = native
            jax.clear_caches()


def _shift(address: jax.Array, mask: AttentionMask, lag: int) -> jax.Array:
    """Use the existing two-token CP left halo and its transpose in both arms."""
    flat = address.reshape(*address.shape[:2], -1)
    taps = jnp.zeros((SKIP_KEYS + 1, flat.shape[-1]), flat.dtype).at[lag].set(1)
    ids = mask.segment_ids[0] if mask.segment_ids is not None else None
    shifted = short_conv(taps, flat, ids, batch_axes=BATCH_AXES, implementation="reference")
    return shifted.reshape(address.shape)


def _read(layer: CausalSelfAttention, x: jax.Array, mask: AttentionMask, lag: int) -> jax.Array:
    """Compute one causal read per logical global KV head, then reuse the output path."""
    cfg = layer.cfg
    axis = _sequence_axis_of(x)
    dim = cfg.inferred_head_dim
    heads = cfg.global_kv_heads or cfg.stored_kv_heads

    def project(weight):
        flat = jnp.einsum("bsh,hd->bsd", x, weight)
        flat = reshard(flat, P(BATCH_AXES, axis, None))
        return flat[:, :, : heads * dim].reshape(*x.shape[:2], heads, dim)

    address = rms_norm(project(layer.w_k))
    values = project(layer.w_v)
    keys = _shift(address, mask, lag)
    queries = QUERY_SCALE * address
    # Native SM100 accepts only grouped queries. Generic FA4 supports a
    # single query per KV. Preserve deterministic SM100 with four copies.
    if cfg.attention_implementation == "gpu_fa4_cute_sm100":
        cfg = replace(cfg, attention_implementation="gpu_fa4_cute")
    elif cfg.attention_implementation == "gpu_fa4_cute_sm100_deterministic":
        queries = align_kv_heads(queries, num_q_heads=4 * heads)
    read = _exclusive_attention(cfg, axis, queries, keys, values, mask)
    if read.shape[2] != heads:
        read = read[:, :, ::4]
    # Repeat only the result. The key/value gather and long softmax stay small.
    read = align_kv_heads(read, num_q_heads=cfg.num_heads)
    read = layer._output_gate(x) * read
    flat = jnp.reshape(read, (*x.shape[:2], cfg.num_heads * dim), out_sharding=P(BATCH_AXES, axis, "model"))
    return jnp.einsum("bsh,hd->bsd", flat, layer.w_o, out_sharding=P(BATCH_AXES, axis, None))


class _InductionAttention(eqx.Module):
    original: CausalSelfAttention
    rule: InductionRead = eqx.field(static=True)

    def __call__(self, x, mask: AttentionMask, *, disable_rope, is_global, global_query_scale):
        base = self.original(
            x, mask, disable_rope=disable_rope, is_global=is_global, global_query_scale=global_query_scale
        )
        if x.shape[1] <= self.rule.floor:
            return base
        return jax.lax.cond(is_global, lambda: self._mix(x, mask, base), lambda: base)

    def _mix(self, x: jax.Array, mask: AttentionMask, base: jax.Array) -> jax.Array:
        assert mask.is_causal and mask.fa4_bounds is not None
        lower, valid = mask.fa4_bounds
        n = _visible_full_causal_keys(lower, valid)
        # Protect the padding tile hints. Every retained row starts at
        # document_start + 2 even for lag one, so both controls see the same V.
        start = lower + jnp.minimum(n - 1, SKIP_KEYS)
        restricted = mask.with_fa4_bounds(start, valid & (n > SKIP_KEYS))
        extra = _read(self.original, x, restricted, self.rule.lag)
        weight = WEIGHT * _progress(n, self.rule.floor)
        current = base.astype(jnp.float32)
        mixed = current + weight[..., None] * (extra.astype(jnp.float32) - current)
        return jnp.where((n > self.rule.floor)[..., None], mixed.astype(base.dtype), base)
