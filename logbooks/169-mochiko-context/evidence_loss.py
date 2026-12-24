# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Weight full-context CE using evidence from preceding supervised labels.

The comparison is a detached forward on the same row, with extra boundaries
spaced 65536 tokens apart. A row-prefix hash determines their phase. The
main forward alone supplies router updates and the original z-loss.

At predictor i the current gate uses observed labels through token i. The
delayed control ends 2048 positions earlier. Both gates use the same scored
population. Hold the CE normalizer at 1 + strength * prior, since normalizing
by the realized gates would feed later evidence back into earlier weights.
The common supervised denominator is the one used by Grug's main loss.

The audit returns exactly zero auxiliary loss. For all modes, advantage is
cut CE minus full CE in nats on the *next* label. Gate mass is the sum of
loss_weight * gate. Ratio is the proposed total weight divided by the native
total. Moved is the fraction redistributed after removing that global scale
for diagnostics only. Negative uses the opposite sign of the current cues.
"""

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from levanter.grug.attention import AttentionMask
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss

from experiments.grug.moe_hero_ep.model import _BATCH_AXES, _CE_BLOCK_SIZES, Transformer


class Evidence(StrEnum):
    AUDIT = "audit"
    CURRENT = "current"
    DELAYED = "delayed"


class Gates(NamedTuple):
    current: jax.Array
    delayed: jax.Array
    negative: jax.Array


@dataclass(frozen=True)
class EvidenceObjective:
    """Grug auxiliary_loss for packed 262K rows. All settings enter the training fingerprint."""

    mode: Evidence
    width: int = 65_536
    min_full: int = 98_304
    min_cut: int = 49_152
    lookback: int = 64
    delay: int = 2048
    clip: float = 1.0
    threshold: float = 4.0
    strength: float = 2.0
    prior: float = 0.02
    seed: int = 169
    prefix: int = 64

    def __post_init__(self):
        if not isinstance(self.mode, Evidence) or not 0 < self.prefix <= self.min_full:
            raise ValueError("Use an Evidence mode and a causal row prefix")
        if (
            min(self.lookback, self.delay) < 1
            or not self.lookback + self.delay < self.min_cut <= self.width < self.min_full
        ):
            raise ValueError("Both evidence windows must fit inside the comparison segment")
        if not 0 <= self.prior <= 1 or not all(
            math.isfinite(x) and x > 0 for x in (self.clip, self.threshold, self.strength)
        ):
            raise ValueError("Expected positive finite gate settings and a prior share in [0,1]")

    def split(self, tokens, ids, weights):
        """Intersect row-phased cuts with contiguous documents and select shifted labels."""
        salt = jax.random.bits(jax.random.key(self.seed), (self.prefix,), dtype=jnp.uint32)
        code = jnp.sum(tokens[:, : self.prefix].astype(jnp.uint32) * salt, axis=1, dtype=jnp.uint32)
        phase = (code % self.width).astype(jnp.int32)
        index = jnp.arange(tokens.shape[1], dtype=jnp.int32)[None, :]
        offset = (index + phase[:, None]) % self.width
        start = jnp.pad(ids[:, 1:] != ids[:, :-1], ((0, 0), (1, 0)), constant_values=True)
        lower = jax.lax.associative_scan(jnp.maximum, jnp.where(start, index, 0), axis=1)
        full = index - lower + 1
        cut = jnp.minimum(full, offset + 1)
        split_ids = jnp.where(ids >= 0, jnp.cumsum(start | (offset == 0), axis=1, dtype=jnp.int32), -1)
        # The final predictor before an artificial cut still predicts across it.
        same_next = jnp.pad(~start[:, 1:], ((0, 0), (0, 1)))
        eligible = (ids >= 0) & same_next & (weights > 0) & (full > self.min_full) & (cut >= self.min_cut)
        return split_ids, eligible

    def gates(self, advantage, weights, eligible) -> Gates:
        """Compute both exclusive windows on complete rows of detached scalar losses."""
        observed = jax.lax.stop_gradient(jnp.where(weights > 0, jnp.clip(advantage, -self.clip, self.clip), 0.0))
        previous = jnp.pad(observed[:, :-1], ((0, 0), (1, 0)))
        # At every eligible i, even i - delay - lookback lies inside the current cut document.
        evidence = jax.lax.reduce_window(
            previous, 0.0, jax.lax.add, (1, self.lookback), (1, 1), ((0, 0), (self.lookback - 1, 0))
        )
        delayed = jnp.pad(evidence[:, : -self.delay], ((0, 0), (self.delay, 0)))

        def gate(score):
            return jnp.where(eligible, jnp.clip(score / self.threshold, 0.0, 1.0), 0.0)

        return Gates(gate(evidence), gate(delayed), gate(-evidence))

    def terms(self, full, cut, weights, eligible) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Compute the CE correction and paired persistence statistics across all devices."""
        spec = P(_BATCH_AXES)
        advantage = reshard(jax.lax.stop_gradient(cut - full), spec)
        weights = reshard(weights, spec)
        gates = jax.shard_map(self.gates, mesh=get_abstract_mesh(), in_specs=(spec,) * 3, out_specs=spec)(
            advantage, weights, eligible
        )
        total = jnp.sum(weights)
        denominator = jnp.where(total > 0, total, 1.0)
        normalizer = 1.0 + self.strength * self.prior
        stats = {"supervised_mass": total}
        for name, gate in (("plain", eligible), *gates._asdict().items()):
            weighted = weights * gate
            mass = jnp.sum(weighted)
            stats[f"{name}_mass"] = mass
            stats[f"{name}_advantage"] = jnp.sum(weighted * advantage) / jnp.where(mass > 0, mass, 1.0)
            if name in ("current", "delayed"):
                share = mass / denominator
                mean = 1.0 + self.strength * share
                stats[f"{name}_ratio"] = mean / normalizer
                stats[f"{name}_moved"] = (
                    self.strength * jnp.sum(weights * jnp.abs(gate - share)) / (2 * denominator * mean)
                )
        stats["eligible_fraction"] = stats["plain_mass"] / denominator
        if self.mode == Evidence.AUDIT:
            # One unplaced result disables JAX's memory-kind checks for all donated buffers.
            # Keep device QB betas from aliasing a same-shaped pinned optimizer output.
            return reshard(jnp.zeros((), jnp.float32), P()), stats

        gate = gates.current if self.mode == Evidence.CURRENT else gates.delayed
        delta = weights * (self.strength / normalizer) * (gate - self.prior)
        # Only the scalar evidence crosses CP seams. Keep CE's cotangent on the original token shard.
        delta = reshard(delta, jax.typeof(full).sharding.spec)
        return jnp.sum(delta * full) / denominator, stats

    def __call__(
        self, model: Transformer, hidden: jax.Array, tokens: jax.Array, loss_weight: jax.Array, mask: AttentionMask
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        mesh = get_abstract_mesh()
        if mesh.shape["model"] != 1 or tokens.shape[1] <= self.min_full:
            raise ValueError("Paired evidence needs long rows and a replicated vocabulary")
        if not mask.is_causal or mask.segment_ids is None or not model.config.report_capacity_overflow:
            raise ValueError("Use causal document masks with expert overflow reporting")
        spec = P(_BATCH_AXES)
        ids, eligible = jax.shard_map(self.split, mesh=mesh, in_specs=(spec,) * 3, out_specs=spec)(
            reshard(tokens, spec), reshard(mask.segment_ids[0], spec), reshard(loss_weight, spec)
        )
        detached = jax.lax.stop_gradient(model)
        cut_hidden, router = detached(tokens, mask=AttentionMask.causal().with_segment_ids(ids))
        labels = jnp.pad(tokens[:, 1:], ((0, 0), (0, 1))).astype(jnp.int32)

        def ce(states, head):
            return fused_linear_softmax_cross_entropy_loss(
                states, head, labels, reduction="none", implementation="xla_fast_bwd", block_sizes=_CE_BLOCK_SIZES
            )

        full = ce(hidden, model.output_proj)
        cut = ce(cut_hidden, detached.output_proj)
        extra, stats = self.terms(full, cut, loss_weight, eligible)
        # Match the native train/router/capacity_overflow_rate_mean and moe/drop_fraction.
        valid = jnp.sum(router["routing_counts_per_layer"].astype(jnp.float32), axis=-1)
        dropped = router["capacity_overflow_per_layer"].astype(jnp.float32)
        stats["cut_overflow_rate_mean"] = jnp.mean(dropped / jnp.maximum(valid, 1.0))
        stats["cut_drop_fraction"] = jnp.sum(dropped) / jnp.maximum(jnp.sum(valid), 1.0)
        return extra, stats
