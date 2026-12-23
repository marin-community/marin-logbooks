# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train one long-context view to back off toward a 4K view on distracting history.

Pass DistillObjective(mode) as the Grug trainer's auxiliary_loss on a CP1 mesh.
All three arms add the same supervised short-view loss. In the KL arms the
short teacher and its mixing probabilities are detached. Only the original
forward supplies routing statistics and quantile-bias updates to the trainer.
"""

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from levanter.grug.attention import AttentionMask, fa4_cute_segment_bounds

from experiments.grug.moe_hero_ep.model import _BATCH_AXES, Transformer


class Distill(StrEnum):
    CE = "ce"
    CONSTANT = "constant"
    ADAPTIVE = "adaptive"


class Crop(NamedTuple):
    tokens: jax.Array
    segments: jax.Array
    positions: jax.Array
    targets: jax.Array
    weights: jax.Array


def crop_rows(tokens, weights, starts, valid, *, crop: int, floor: int, predictors: int) -> Crop:
    """Choose one crop uniformly over supervised final labels with a complete late prefix.

    At final label j the short inputs are [j-crop, j). Every scored predictor
    in [j-predictors, j) sees strictly more than floor keys in the full view.
    Grug's contiguous document start at j protects the last label as well.
    """
    batch, length = tokens.shape
    supervised = jnp.pad(weights[:, :-1] > 0, ((0, 0), (1, 0)))
    eligible = valid & supervised & (jnp.arange(length) - starts >= floor + predictors)
    ranks = jnp.cumsum(eligible, axis=1)
    count = ranks[:, -1]
    # Prefix-derived randomness survives row balancing and restart. No scored
    # successor or later token ID enters the seed, even at the earliest crop.
    prefix = tokens[:, : min(floor, 256)].astype(jnp.uint32)
    seeds = jnp.sum(prefix * (1 + jnp.arange(prefix.shape[1], dtype=jnp.uint32)), axis=1)
    draw = jax.vmap(lambda seed: jax.random.uniform(jax.random.key(seed)))(seeds)
    rank = (draw * count).astype(jnp.int32)
    end = jnp.where(count > 0, jnp.argmax(ranks > rank[:, None], axis=1), crop)
    rows = jnp.arange(batch)[:, None]
    inputs = tokens[rows, end[:, None] + jnp.arange(-crop, 0)]
    positions = end[:, None] + jnp.arange(-predictors, 0)
    active = (count > 0)[:, None]
    segments = jnp.where(active, jnp.zeros_like(inputs), -1)
    return Crop(
        inputs,
        segments,
        positions,
        tokens[rows, positions + 1],
        jnp.where(active, jnp.maximum(weights[rows, positions], 0), 0.0),
    )


def short_probabilities(short_logp: jax.Array, full_logp: jax.Array, valid: jax.Array) -> jax.Array:
    """Exclusive two-view posterior for history_ensemble.Rule(0.5, 0.25, 0.9375).

    The 2:1 full/short prior is in natural log odds. A masked label supplies no
    evidence. The carry is discounted once per prediction position.
    """
    observations = jax.lax.stop_gradient(jnp.where(valid, full_logp - short_logp, 0.0))

    def update(evidence, observation):
        short = jax.nn.sigmoid(-math.log(2.0) - evidence)
        return (15 / 16) * evidence + 0.25 * observation, short

    _, probabilities = jax.lax.scan(update, jnp.zeros_like(observations[:, 0]), observations.T)
    return probabilities.T


def paired_terms(short_logits, full_logits, targets, weights, mode: Distill):
    """Return per-predictor CE, gated KL and short probability for the selected arm."""
    short = jax.nn.log_softmax(short_logits, axis=-1)
    short_logp = jnp.take_along_axis(short, targets[..., None], axis=-1)[..., 0]
    if mode == Distill.CE:
        return -short_logp, jnp.zeros_like(short_logp), jnp.zeros_like(short_logp)

    teacher = jax.lax.stop_gradient(short)
    full = jax.nn.log_softmax(full_logits, axis=-1)
    kl = jnp.sum(jnp.exp(teacher) * (teacher - full), axis=-1)
    if mode == Distill.CONSTANT:
        probability = jnp.full_like(kl, 1 / 3)
    else:
        full_logp = jnp.take_along_axis(full, targets[..., None], axis=-1)[..., 0]
        probability = short_probabilities(short_logp, full_logp, weights > 0)
    # With a detached mixture teacher the full-logit gradient is exactly
    # p_short_view * (distribution_full - distribution_short).
    return -short_logp, probability * kl, probability


@dataclass(frozen=True)
class DistillObjective:
    """Add short CE and optional full-history distillation to Grug's main loss."""

    mode: Distill
    strength: float = 0.05
    crop: int = 4096
    predictors: int = 64
    floor: int = 16384

    def __post_init__(self):
        if not isinstance(self.mode, Distill) or not 0 < self.predictors <= self.crop <= self.floor:
            raise ValueError("Use a Distill arm and 0 < predictors <= crop <= floor")
        if not math.isfinite(self.strength) or self.strength <= 0:
            raise ValueError("Use a finite positive strength")

    def __call__(
        self, model: Transformer, hidden: jax.Array, tokens: jax.Array, loss_weight: jax.Array, mask: AttentionMask
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        mesh = get_abstract_mesh()
        if mesh.shape["context"] != 1 or mesh.shape["model"] != 1:
            raise ValueError("Distillation requires unsharded sequences and vocabularies")
        batch, length = tokens.shape
        if mask.segment_ids is None or not mask.is_causal or length <= self.floor + self.predictors:
            raise ValueError("Expected packed, causal rows long enough for one late crop")
        starts, valid = fa4_cute_segment_bounds(
            AttentionMask.causal().with_segment_ids(mask.segment_ids[0]),
            batch_size=batch,
            seq_len=length,
            sliding_window=None,
        )
        spec = P(_BATCH_AXES)

        def select(ids, weights, lower, active):
            return crop_rows(ids, weights, lower, active, crop=self.crop, floor=self.floor, predictors=self.predictors)

        selected = jax.shard_map(select, mesh=mesh, in_specs=(spec,) * 4, out_specs=spec)(
            tokens, loss_weight, starts, valid
        )
        short_hidden, _ = model(selected.tokens, mask=AttentionMask.causal().with_segment_ids(selected.segments))

        def terms(short, full, positions, targets, weights, head):
            def project(states):
                return jnp.einsum("btd,dv->btv", states, head, preferred_element_type=jnp.float32)

            rows = jnp.arange(full.shape[0])[:, None]
            short_logits = project(short)
            full_logits = project(full[rows, positions]) if self.mode != Distill.CE else None
            return paired_terms(short_logits, full_logits, targets, weights, self.mode)

        ce, gated_kl, probability = jax.shard_map(terms, mesh=mesh, in_specs=(spec,) * 5 + (P(),), out_specs=spec)(
            short_hidden[:, -self.predictors :],
            hidden,
            selected.positions,
            selected.targets,
            selected.weights,
            reshard(model.output_proj, P()),
        )
        # A mean over B*T independent contributions is noisier than one over
        # B*S by sqrt(S/T). Use the fixed B*T denominator even on sparse batches
        # so one eligible row never takes the whole auxiliary gradient budget.
        scale = self.strength * math.sqrt(self.predictors / length)
        weights = selected.weights
        extra = scale * jnp.mean(weights * (ce + gated_kl))
        mass = jnp.maximum(jnp.sum(weights), 1.0)
        return extra, {
            "row_fraction": jnp.mean(jnp.any(weights > 0, axis=1)),
            "target_fraction": jnp.mean(weights > 0),
            "short_ce": jnp.sum(weights * ce) / mass,
            "gated_kl": jnp.sum(weights * gated_kl) / mass,
            "short_probability": jnp.sum(weights * probability) / mass,
        }
