# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Restrict one interior global attention layer during training only.

Both arms remove min(max(n - L, 0), L) visible keys when a document has
n keys including the query. Near keeps the newest remaining keys. Far
moves each K/V at j-L into slot j once that slot is L tokens into its
document. For L < n < 2L this cyclically orders the first L keys. From
2L on, it retains the first n-L keys. Each view uses every retained key
once in a single attention call. Local layers and all other global layers
keep their ordinary attention.

The worker installs the change only inside Grug's training loss. Its
auxiliary term is zero and reports exposure and sampled next-token losses.
All checkpoints and inference calls use the ordinary model tree.
"""

import logging
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import wraps
from typing import Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from levanter.grug.attention import AttentionMask, fa4_cute_segment_bounds
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss
from rigging.timing import Duration

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep import model as grug
from experiments.grug.moe_hero_ep import train as trainer

logger = logging.getLogger(__name__)

# One-based layer number and expected model depth, from the direct 65K handoff.
HISTORY_LAYERS = {"d1024": (8, 12), "d1536": (12, 16), "d2048": (16, 22)}
HISTORY_SEEDS = {"d1024": 262145, "d1536": 262144, "d2048": 262144}
HISTORY_SMOKES = {
    "far": "cg169-d1024-262k-x16-8-direct65-inherit-view-far-b852aae5",
    "near": "cg169-d1024-262k-x16-8-direct65-inherit-view-near-6721bd13",
}
HISTORY_PILOTS = {
    ("d1024", "far"): "cg169-d1024-262k-x16-64-direct65-inherit-view-far-a77d5945",
    ("d1024", "near"): "cg169-d1024-262k-x16-64-direct65-inherit-view-near-b1191027",
    ("d1536", "far"): "cg169-d1536-262k-x16-64-direct65-inherit-view-far-3ff230c5",
    ("d1536", "near"): "cg169-d1536-262k-x16-64-direct65-inherit-view-near-73d5b0d6",
    ("d2048", "far"): "cg169-d2048-262k-x16-64-direct65-inherit-view-far-gb200-020d9370",
    ("d2048", "near"): "cg169-d2048-262k-x16-64-direct65-inherit-view-near-gb200-58f594cc",
}


class View(StrEnum):
    FAR = "far"
    NEAR = "near"


_RADIX = 1 << 9
PAIR_BASE = _RADIX**2


def _pair_limbs(counts: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return an exact attention pair total as hi * 262144 + lo.

    At most 2**22 queries with at most 2**18 keys each. Splitting each
    count before reducing keeps both partial sums and the carried upper
    sum at most 2**31. Final limbs fit even a float32 metric transport.
    """
    if counts.size > 2**22 or counts.shape[1] > PAIR_BASE:
        raise ValueError("Pair telemetry supports up to 2**22 queries and 262144 keys")
    values = counts.astype(jnp.uint32)
    low = jnp.sum(values % _RADIX, dtype=jnp.uint32)
    high = jnp.sum(values // _RADIX, dtype=jnp.uint32) + low // _RADIX
    return high // _RADIX, (high % _RADIX) * _RADIX + low % _RADIX


def _pair_stats(n: jax.Array, valid: jax.Array, width: int) -> dict[str, jax.Array]:
    native = jnp.where(valid, n, 0)
    # The two key sets each have this many members missing from the other.
    removed = jnp.clip(native - width, 0, width)
    native_hi, native_lo = _pair_limbs(native)
    removed_hi, removed_lo = _pair_limbs(removed)
    pairs = jnp.sum(native.astype(jnp.float32))
    unique = jnp.sum(removed.astype(jnp.float32))
    return {
        "native_pairs": pairs,
        "retained_pairs": pairs - unique,
        "unique_pairs": unique,
        "native_pairs_hi": native_hi,
        "native_pairs_lo": native_lo,
        "removed_pairs_hi": removed_hi,
        "removed_pairs_lo": removed_lo,
    }


def _previous(x: jax.Array, width: int) -> jax.Array:
    """Shift by whole context shards without gathering K/V. The transpose shifts gradients back."""
    mesh = get_abstract_mesh()
    cp = mesh.shape["context"]
    if cp == 1:
        # Earlier slots are discarded by the within-document guard.
        return jnp.roll(x, width, axis=1)
    spec = jax.typeof(x).sharding.spec
    local = x.shape[1] // cp
    if spec[1] != "context" or width % local:
        raise ValueError("Far history needs a whole number of contiguous context shards")
    offset = width // local
    perm = tuple((i, i + offset) for i in range(cp - offset))
    return jax.shard_map(
        lambda block: jax.lax.ppermute(block, "context", perm),
        mesh=mesh,
        in_specs=spec,
        out_specs=spec,
    )(x)


class _LayerMask(AttentionMask):
    selected: jax.Array | None = None


class _LayerAttention(eqx.Module):
    original: grug.CausalSelfAttention
    selected: jax.Array

    def __call__(self, x, mask: AttentionMask, *, disable_rope, is_global, global_query_scale):
        marked = _LayerMask(
            is_causal=mask.is_causal,
            segment_ids=mask.segment_ids,
            sliding_window=mask.sliding_window,
            fa4_bounds=mask.fa4_bounds,
            context_halo=mask.context_halo,
            selected=self.selected & is_global & disable_rope,
        )
        return self.original(
            x, marked, disable_rope=disable_rope, is_global=is_global, global_query_scale=global_query_scale
        )


@dataclass(frozen=True)
class HistoryView:
    """Training worker rule and Grug auxiliary sufficient statistics."""

    mode: View
    layer: int
    width: int = 65_536
    sample_stride: int = 64

    def __post_init__(self):
        if not isinstance(self.mode, View) or self.layer <= 0 or self.width <= 0 or self.sample_stride < 2:
            raise ValueError("Use a registered history arm, positive layer and width and a stride of at least two")

    @classmethod
    def for_model(cls, size: str, mode: View, config: grug.GrugModelConfig):
        """Bind the selected global layer to a supported 262K recipe."""
        if size not in HISTORY_LAYERS:
            raise ValueError("--history-view requires d1024, d1536 or d2048")
        layer, depth = HISTORY_LAYERS[size]
        rule = cls(mode, layer)
        if config.num_layers != depth or config.max_seq_len != 4 * rule.width:
            raise ValueError("Unexpected history-view depth or length")
        rule.validate(config)
        return rule

    def validate(self, config: grug.GrugModelConfig) -> None:
        if self.layer >= config.num_layers or self.layer % config.global_every:
            raise ValueError("The selected history layer must be an interior global NoPE layer")
        if config.history_gradient is not None or config.query_gate is not None:
            raise ValueError("Use native attention gradients and query scaling with --history-view")

    def slots(self, k, v, lower, valid):
        """Adjust attention slots after K convolution, normalization and query scaling."""
        n = grug._visible_full_causal_keys(lower, valid)
        lower = lower + jnp.clip(n - self.width, 0, self.width)
        if self.mode == View.FAR:
            # Every selected origin is within the contiguous run of the receiving slot.
            eligible = (n > self.width)[..., None, None]
            k = jnp.where(eligible, _previous(k, self.width), k)
            v = jnp.where(eligible, _previous(v, self.width), v)
        return k, v, lower

    def apply(self, model: grug.Transformer) -> grug.Transformer:
        """Attach a replicated selector to the transient layer scan."""
        self.validate(model.config)
        selected = reshard(jnp.arange(model.config.num_layers) == self.layer - 1, P())
        return eqx.tree_at(
            lambda m: m.stacked_blocks.stacked.attn,
            model,
            replace_fn=lambda layer: _LayerAttention(layer, selected),
        )

    @contextmanager
    def patch(self) -> Iterator[None]:
        """Limit interception to a single worker and the loss carrying this exact rule."""
        native_loss = grug.Transformer.next_token_loss
        native_attention = grug.attention

        @wraps(native_loss)
        def loss(model, *args, **kwargs):
            if kwargs.get("auxiliary_loss") == self:
                model = self.apply(model)
            return native_loss(model, *args, **kwargs)

        @wraps(native_attention)
        def attention(q, k, v, mask, **kwargs):
            if isinstance(mask, _LayerMask):
                assert mask.fa4_bounds is not None and mask.selected is not None
                lower, valid = mask.fa4_bounds
                k, v, lower = jax.lax.cond(
                    mask.selected,
                    lambda: self.slots(k, v, lower, valid),
                    lambda: (k, v, lower),
                )
                mask = replace(mask, fa4_bounds=(lower, valid), selected=None)
            # The surrounding native _exclusive_attention still projects the
            # returned value against the unshifted value at the query itself.
            return native_attention(q, k, v, mask, **kwargs)

        jax.clear_caches()
        grug.Transformer.next_token_loss = loss
        grug.attention = attention
        try:
            yield
        finally:
            grug.attention = native_attention
            grug.Transformer.next_token_loss = native_loss
            jax.clear_caches()

    def __call__(
        self, model: grug.Transformer, hidden: jax.Array, tokens: jax.Array, loss_weight: jax.Array, mask: AttentionMask
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        if not isinstance(model.stacked_blocks.stacked.attn, _LayerAttention):
            raise ValueError("History view needs the dedicated training worker")
        if not mask.is_causal or mask.segment_ids is None or mask.sliding_window is not None:
            raise ValueError("History view requires full causal document masks")
        batch, length = tokens.shape
        if length % self.sample_stride or length <= self.width:
            raise ValueError("Expected whole diagnostic strides and rows longer than the selected width")
        lower, valid = fa4_cute_segment_bounds(mask, batch_size=batch, seq_len=length, sliding_window=None)
        n = grug._visible_full_causal_keys(lower, valid)
        weights = jnp.where(valid, loss_weight, 0.0)
        total = jnp.sum(weights)
        late = n > self.width
        active = jnp.sum(weights * late)
        stats = {
            "supervised_mass": total,
            "active_mass": active,
            "active_fraction": active / jnp.maximum(1.0, total),
            "long_mass": jnp.sum(weights * (n >= 2 * self.width)),
            "shifted_slots": jnp.sum(late) if self.mode == View.FAR else reshard(jnp.zeros((), jnp.int32), P()),
            **_pair_stats(n, valid, self.width),
        }

        # Sample the same predictors from both arms. No second transformer
        # forward and no gradient from the diagnostic projection.
        first = self.sample_stride // 2 - 1
        pred = slice(first, None, self.sample_stride)
        target = slice(first + 1, None, self.sample_stride)
        ce = fused_linear_softmax_cross_entropy_loss(
            jax.lax.stop_gradient(hidden[:, pred]),
            jax.lax.stop_gradient(model.output_proj),
            tokens[:, target],
            reduction="none",
            implementation="xla_fast_bwd",
            block_sizes=grug._CE_BLOCK_SIZES,
        )
        ce = reshard(ce, P(grug._BATCH_AXES))
        for name, group in (("short", ~late), ("late", late)):
            sample = (weights * group)[:, pred]
            mass = jnp.sum(sample)
            stats[f"{name}_sample_mass"] = mass
            stats[f"{name}_sample_ce"] = jnp.sum(sample * ce) / jnp.where(mass > 0, mass, 1.0)
        return reshard(jnp.zeros((), jnp.float32), P()), stats


@runtime_checkable
class AttentionTrainingHook(Protocol):
    def patch(self) -> AbstractContextManager[None]: ...


def _worker(config: trainer.GrugRunConfig) -> None:
    view = config.trainer.auxiliary_loss
    if not isinstance(view, AttentionTrainingHook):
        raise ValueError("Attention training requires a worker hook")
    logger.info("Training with attention hook %s", view)
    with view.patch():
        trainer._run_grug_local(config)


def run_attention_training(config: trainer.GrugRunConfig) -> None:
    """Use the hero dispatch settings with a worker-local training hook."""
    execution = config.trainer
    run_id = execution.trainer.id
    if run_id is None or not isinstance(execution.auxiliary_loss, AttentionTrainingHook) or config.eval is not None:
        raise ValueError("Use a named attention pilot without in-loop evaluation")
    trainer._apply_hero_ep_runtime_defaults(
        inline_watch_enabled=execution.trainer.watch.is_enabled and execution.watch_mode == trainer.WatchMode.INLINE,
        processes_per_task=config.processes_per_task,
        moe_implementation=config.model.moe_implementation,
        remat_mode=config.model.remat_mode,
    )
    dispatch_grug_training_run(
        run_id=run_id,
        config=config,
        local_entrypoint=_worker,
        resources=config.resources,
        processes_per_task=config.processes_per_task,
        max_retries_failure=config.max_retries_failure,
        max_task_failures=config.max_task_failures,
        termination_grace=(
            None if config.termination_grace_seconds is None else Duration.from_seconds(config.termination_grace_seconds)
        ),
    )
