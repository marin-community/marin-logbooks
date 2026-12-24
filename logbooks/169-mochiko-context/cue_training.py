# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Supervise a global attention layer on sparse, distant continuation cues."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from functools import wraps

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from levanter.grug.attention import AttentionMask, fa4_cute_segment_bounds
from levanter.grug.grug_moe import MOE_DROPPED_ASSIGNMENTS_METRIC

from experiments.grug.moe_hero_ep import model as grug

from .cue_attention import cue_loss
from .cue_targets import CueBatch, sample_cues
from .history_view import HISTORY_LAYERS

CUE_AUDIT = "cg169-d1024-262k-x16-8-direct65-inherit-cue-audit-d5a10468"
CUE_PILOTS = {
    ("d1024", "aligned"): "cg169-d1024-262k-x16-64-direct65-inherit-cue-aligned-57db8f71",
    ("d1024", "shifted"): "cg169-d1024-262k-x16-64-direct65-inherit-cue-shifted-0461ae52",
    ("d1536", "aligned"): "cg169-d1536-262k-x16-64-direct65-inherit-cue-aligned-45f78f42",
    ("d1536", "shifted"): "cg169-d1536-262k-x16-64-direct65-inherit-cue-shifted-9ff8bf33",
    ("d2048", "aligned"): "cg169-d2048-262k-x16-64-direct65-inherit-cue-aligned-gb200-3a4301a8",
    ("d2048", "shifted"): "cg169-d2048-262k-x16-64-direct65-inherit-cue-shifted-gb200-5b5f3364",
}
_FIELDS = ("loss", "cue_mass", "cue_eligible", "cue_ce", "cue_margin", "cue_accuracy")
_STATS_KEY = "_cue_terms"


class Cue(StrEnum):
    AUDIT = "audit"
    ALIGNED = "aligned"
    SHIFTED = "shifted"


@dataclass
class _Terms:
    values: dict[str, jax.Array] | None = None

    def bind(self, values: dict[str, jax.Array]):
        if self.values is not None:
            raise RuntimeError("Repeated attention or scan reduction")
        self.values = values

    def consume(self) -> dict[str, jax.Array]:
        result, self.values = self.values, None
        if result is None:
            raise RuntimeError("Missing attention or scan reduction")
        return result


@dataclass
class _BlockCall:
    sample: CueBatch
    selected: jax.Array
    terms: _Terms


# Each binding lives inside a single trace. Only the explicit scan outputs
# carry values from a rematerialized block into the surrounding loss.
_BLOCK: ContextVar[_BlockCall | None] = ContextVar("cue_block", default=None)
_STACK: ContextVar[_Terms | None] = ContextVar("cue_stack", default=None)


class _SupervisedBlock(eqx.Module):
    block: grug.Block
    selected: jax.Array
    sample: CueBatch

    def __call__(self, x, mask, disable_rope, is_global, global_query_scale, replay):
        terms = _Terms()
        current = _BLOCK.set(_BlockCall(self.sample, self.selected & disable_rope & is_global, terms))
        try:
            output, stats = self.block(x, mask, disable_rope, is_global, global_query_scale, replay)
            return output, {**stats, _STATS_KEY: terms.consume()}
        finally:
            _BLOCK.reset(current)


@dataclass(frozen=True)
class CueTraining:
    """Add sampled-key cross entropy to one global layer. Keep ordinary token CE unchanged."""

    mode: Cue
    layer: int
    count: int = 128
    guard: int = 65_536
    negatives: int = 31
    strength: float = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "strength", 0.0 if self.mode == Cue.AUDIT else 2.0)

    @classmethod
    def for_model(cls, size: str, mode: Cue, config: grug.GrugModelConfig):
        if size not in HISTORY_LAYERS or not isinstance(mode, Cue):
            raise ValueError("--cue-loss supports d1024, d1536 and d2048")
        layer, depth = HISTORY_LAYERS[size]
        rule = cls(mode, layer)
        if config.num_layers != depth or config.max_seq_len != 4 * rule.guard or layer % config.global_every:
            raise ValueError("Expected a registered global layer and 262K pack")
        if config.history_gradient is not None or config.query_gate is not None:
            raise ValueError("--cue-loss needs the native attention path")
        return rule

    def sample(self, tokens, weights, mask: AttentionMask) -> tuple[CueBatch, dict[str, jax.Array]]:
        """Choose training keys before reading successor values for diagnostics."""
        if mask.segment_ids is None or not mask.is_causal or weights is None:
            raise ValueError("Expected packed document masks and token weights")
        rows = P(grug._BATCH_AXES)
        lower, valid = fa4_cute_segment_bounds(
            AttentionMask.causal().with_segment_ids(reshard(mask.segment_ids[0], rows)),
            batch_size=tokens.shape[0],
            seq_len=tokens.shape[1],
            sliding_window=None,
        )

        def per_row(ids, mass, start, active):
            sample = sample_cues(ids, mass, start, active, count=self.count, guard=self.guard, negatives=self.negatives)
            batch = jnp.arange(ids.shape[0])[:, None]
            labels = ids[batch, sample.positions + 1]

            def correct(keys):
                return jnp.sum((labels == ids[batch, keys]) * sample.weights, axis=1, dtype=jnp.float32)

            positive = sample.keys[:, :, 0]
            return sample, {
                "cue_matches": correct(positive),
                "cue_shifted_matches": correct(positive + 1),
                "cue_random_matches": correct(sample.keys[:, :, 1]),
                "cue_count": jnp.sum(sample.weights > 0, axis=1, dtype=jnp.float32),
                "cue_rows": jnp.any(sample.weights > 0, axis=1).astype(jnp.float32),
            }

        sample, totals = jax.shard_map(
            per_row, mesh=get_abstract_mesh(), in_specs=(rows, rows, rows, rows), out_specs=(rows, rows)
        )(reshard(tokens, rows), reshard(weights, rows), lower, valid)
        return sample, jax.tree.map(lambda a: reshard(jnp.sum(a), P()), totals)

    def apply(self, model: grug.Transformer, sample: CueBatch) -> grug.Transformer:
        """Bind small index arrays as scan inputs, leaving checkpoint parameters intact."""
        depth = model.config.num_layers
        if not 0 < self.layer < depth or self.layer % model.config.global_every:
            raise ValueError("Expected an interior global layer")
        selected = reshard(jnp.arange(depth) == self.layer - 1, P())
        repeated = jax.tree.map(
            lambda x: reshard(jnp.broadcast_to(x, (depth, *x.shape)), P(None, grug._BATCH_AXES)), sample
        )
        return eqx.tree_at(
            lambda m: m.stacked_blocks.stacked,
            model,
            replace_fn=lambda block: _SupervisedBlock(block, selected, repeated),
        )

    def __call__(self, model, hidden, tokens, loss_weight, mask):
        stack = _STACK.get()
        if stack is None:
            raise RuntimeError("Cue training requires the attention worker")
        total = stack.consume()
        loss = total.pop("loss")
        return reshard(loss * self.strength, P()), total

    @contextmanager
    def patch(self) -> Iterator[None]:
        """Use the native scan, routing reduction and CE with a training-only side output."""
        native_loss = grug.Transformer.next_token_loss
        native_attention = grug._exclusive_attention
        native_reduce = grug.reduce_moe_routing_stats

        @wraps(native_attention)
        def attention(cfg, residual_seq_axis, q, k, v, mask):
            call = _BLOCK.get()
            if call is not None:

                def terms():
                    scores = cue_loss(
                        q,
                        k,
                        call.sample,
                        offset=int(self.mode == Cue.SHIFTED),
                        groups=cfg.global_kv_heads or cfg.num_kv_heads,
                    )
                    return jax.tree.map(lambda a: reshard(a, P()), scores)

                def empty():
                    return {name: reshard(jnp.zeros((), jnp.float32), P()) for name in _FIELDS}

                call.terms.bind(jax.lax.cond(call.selected, terms, empty))
            return native_attention(cfg, residual_seq_axis, q, k, v, mask)

        @wraps(native_reduce)
        def reduce(stats, *args, **kwargs):
            if _STATS_KEY in stats:
                stack = _STACK.get()
                if stack is None:
                    raise RuntimeError("Cue terms outside loss scope")
                stats = dict(stats)
                stack.bind(jax.tree.map(lambda x: reshard(jnp.sum(x), P()), stats.pop(_STATS_KEY)))
            return native_reduce(stats, *args, **kwargs)

        rule = self

        @wraps(native_loss)
        def loss(self: grug.Transformer, token_ids, loss_weight, *, mask=None, **kwargs):
            if kwargs.get("auxiliary_loss") != rule:
                return native_loss(self, token_ids, loss_weight, mask=mask, **kwargs)
            if not kwargs.get("return_router_metrics") or not isinstance(mask, AttentionMask):
                raise ValueError("Cue training needs a packed mask and router statistics")
            sample, diagnostics = rule.sample(token_ids, loss_weight, mask)
            current = _STACK.set(_Terms())
            try:
                value, metrics = native_loss(rule.apply(self, sample), token_ids, loss_weight, mask=mask, **kwargs)
                # Offline summaries keep only the last batch. Log the largest layer overflow
                # each step so zero certifies the whole batch without risking an int32 sum.
                diagnostics["cue_max_drops"] = reshard(jnp.max(metrics[MOE_DROPPED_ASSIGNMENTS_METRIC]), P())
                return value, {**metrics, **{f"train/aux/{k}": v for k, v in diagnostics.items()}}
            finally:
                _STACK.reset(current)

        jax.clear_caches()
        grug.Transformer.next_token_loss = loss
        grug._exclusive_attention = attention
        grug.reduce_moe_routing_stats = reduce
        try:
            yield
        finally:
            grug.reduce_moe_routing_stats = native_reduce
            grug._exclusive_attention = native_attention
            grug.Transformer.next_token_loss = native_loss
            jax.clear_caches()
