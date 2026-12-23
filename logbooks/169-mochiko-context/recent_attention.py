# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mix global NoPE attention with the same operation restricted to recent keys.

Both calls use the native global query scale, including its full-document key
count. Mix after XSA, gating and the output projection, before the branch's
causal convolution. Only global layers evaluate the additional attention.
"""

import math
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
from levanter.grug.attention import AttentionMask

from experiments.grug.moe_hero_ep.model import CausalSelfAttention, Transformer, _visible_full_causal_keys
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

from .query_adapter import _progress

FLOORS = {"ctx65k": 16_384, "ctx262k": 65_536}
WINDOW = 4_096


@dataclass(frozen=True)
class RecentBlend:
    beta: float
    floor: int
    window: int = WINDOW

    def __post_init__(self):
        if not math.isfinite(self.beta) or not 0 < self.window <= self.floor:
            raise ValueError("Expected finite beta and a positive window no larger than the ramp floor")

    def metadata(self) -> dict:
        """Distinguish nonzero mixtures in the existing paired score readers."""
        if self.beta == 0:
            return {}
        recipe = dict(
            recent_rule="global-nope-projected-log4-v1",
            recent_beta=self.beta,
            recent_floor=self.floor,
            recent_window=self.window,
        )
        return dict(**recipe, adapter_sha256=digest(recipe))

    def apply(self, model: Transformer) -> Transformer:
        """Wrap the original scanned attention without changing any weights."""
        if self.beta == 0:
            return model
        if not isinstance(model.stacked_blocks.stacked.attn, CausalSelfAttention):
            raise ValueError("Recent blending needs the original global query scale")
        return eqx.tree_at(
            lambda m: m.stacked_blocks.stacked.attn,
            model,
            replace_fn=lambda original: _RecentAttention(original, self),
        )


class _RecentAttention(eqx.Module):
    original: CausalSelfAttention
    blend: RecentBlend = eqx.field(static=True)

    def __call__(self, x, mask: AttentionMask, *, disable_rope, is_global, global_query_scale):
        def attend(bounds):
            return self.original(
                x, bounds, disable_rope=disable_rope, is_global=is_global, global_query_scale=global_query_scale
            )

        if x.shape[1] <= self.blend.floor:
            return attend(mask)

        def mix():
            assert mask.fa4_bounds is not None
            lower, valid = mask.fa4_bounds
            visible = _visible_full_causal_keys(lower, valid)
            # The current key counts. Invalid rows keep their native sentinel bound.
            recent_lower = lower + jnp.maximum(visible - self.blend.window, 0)
            # Keep both calls inside one branch so the compiler can share the projections.
            full = attend(mask)
            recent = attend(mask.with_fa4_bounds(recent_lower, valid))
            weight = self.blend.beta * _progress(visible, self.blend.floor)
            base = full.astype(jnp.float32)
            mixed = base + weight[..., None] * (recent.astype(jnp.float32) - base)
            return jnp.where((visible > self.blend.floor)[..., None], mixed.astype(full.dtype), full)

        return jax.lax.cond(is_global, mix, lambda: attend(mask))
