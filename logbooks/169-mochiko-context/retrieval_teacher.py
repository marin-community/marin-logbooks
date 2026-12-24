# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Distill a contrast between two short, detached views of each continuation.

Both teachers see the same bridge and causal suffix. Their older passages
come from the same document. The aligned target tilts the native full
distribution by half the clipped teacher log probability difference. The
placebo flips this direction by whole window. Only the native hidden state
receives a KL gradient, with the original supervised mass as denominator.

Gains are changes in gold log probability from tilting, in nats per active
label. Noncopy excludes labels completing a four-gram in either passage.
Gold labels and the copy mask are used only for diagnostics.
"""

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from levanter.grug.attention import AttentionMask

from experiments.grug.moe_hero_ep.model import _BATCH_AXES, Transformer

from .distant_choice import Sample, _local_samples
from .teacher_windows import GRAM, WindowPlan, matches, teacher_windows

STRIPE = 128
EARLY = 128


class Teacher(StrEnum):
    AUDIT = "audit"
    ALIGNED = "aligned"
    RANDOMIZED = "randomized"


class Views(NamedTuple):
    tokens: jax.Array
    segments: jax.Array
    sample: Sample
    copied: jax.Array


class Scores(NamedTuple):
    kl: jax.Array
    native_ce: jax.Array
    teacher_advantage: jax.Array
    aligned_gain: jax.Array
    reversed_gain: jax.Array
    randomized_gain: jax.Array


@dataclass(frozen=True)
class TeacherObjective:
    """Training-only Grug auxiliary loss and audit of both candidate orientations."""

    mode: Teacher
    plan: WindowPlan = field(default_factory=WindowPlan)
    clip: float = 1.0
    tilt: float = 0.5
    strength: float = 2.0

    def __post_init__(self):
        if not isinstance(self.mode, Teacher) or not all(
            math.isfinite(x) and x > 0 for x in (self.clip, self.tilt, self.strength)
        ):
            raise ValueError("Expected a teacher mode and finite positive parameters")

    def prepare(self, tokens, ids, weights) -> Views:
        """Pack pairs consecutively, keeping each 8K teacher view in its own segment."""
        p = self.plan
        batch = tokens.shape[0]
        windows = teacher_windows(tokens, ids, p)
        rows = jnp.arange(batch)[:, None, None]
        valid = windows.signs != 0
        start = jnp.where(valid, windows.positions, p.bridge)[..., None]
        suffix = tokens[rows, start + jnp.arange(-p.bridge, p.labels)]
        retrieved = tokens[rows, windows.retrieved[..., None] + jnp.arange(p.block)]
        control = tokens[rows, windows.control[..., None] + jnp.arange(p.block)]
        copied = matches(suffix[..., p.bridge - GRAM + 1 :], retrieved, control)

        def view(passage):
            return jnp.concatenate((passage, suffix), axis=-1)

        paired = jnp.stack((view(retrieved), view(control)), axis=2)
        segment = jnp.arange(2 * p.windows).reshape(1, p.windows, 2, 1)
        segments = jnp.where(valid[..., None, None], segment, -1)
        packed = jnp.where(valid[..., None, None], paired, 0)
        # Each predictor is one position before its label, including at both ends.
        positions = start - 1 + jnp.arange(p.labels)
        signed = weights[rows, positions] * windows.signs[..., None]
        sample = Sample(positions.reshape(batch, -1), signed.reshape(batch, -1), jnp.sum(valid, axis=1))
        return Views(
            packed.reshape(batch, -1),
            jnp.broadcast_to(segments, packed.shape).reshape(batch, -1),
            sample,
            copied.reshape(batch, -1),
        )

    def _scores(self, native, teachers, head, tokens, sample, *, cp: int) -> Scores:
        # CP owns whole teacher pairs. Only selected student activations move across CP.
        full, positions, signed = _local_samples(native, sample, cp)
        labels = tokens[jnp.arange(tokens.shape[0])[:, None], positions + 1]
        p = self.plan
        batch, slots, hidden = full.shape
        pair = teachers.reshape(batch, p.windows // cp, 2, p.block + p.bridge + p.labels, hidden)
        past = pair[:, :, :, -p.labels - 1 : -1]

        def project(h):
            return jax.nn.log_softmax(jnp.einsum("th,hv->tv", h, head, preferred_element_type=jnp.float32))

        # Recompute stripe projections on backward. Holding all full-vocabulary
        # probabilities until backward would require several GiB per device.
        @jax.checkpoint
        def score(inputs):
            student, retrieved, control, gold, sign = inputs
            native_logp = project(student)
            difference = project(retrieved) - project(control)
            shift = self.tilt * jnp.clip(difference, -self.clip, self.clip)
            base = jax.lax.stop_gradient(native_logp)
            positive = jax.nn.log_softmax(base + shift)
            negative = jax.nn.log_softmax(base - shift)
            random = jnp.where(sign[:, None] > 0, positive, negative)
            target = random if self.mode == Teacher.RANDOMIZED else positive
            kl = jnp.sum(jnp.exp(target) * (target - native_logp), axis=-1)
            index = (jnp.arange(gold.shape[0]), gold)
            return Scores(
                kl,
                -base[index],
                difference[index],
                positive[index] - base[index],
                negative[index] - base[index],
                random[index] - base[index],
            )

        width = math.gcd(batch * slots, STRIPE)
        states = (x.reshape(-1, width, hidden) for x in (full, past[:, :, 0], past[:, :, 1]))
        inputs = (*states, labels.reshape(-1, width), signed.reshape(-1, width))
        scores = jax.lax.map(score, inputs)
        return jax.tree.map(lambda x: x.reshape(batch, slots), scores)

    def terms(self, hidden, teachers, head, tokens, weights, views: Views):
        """Compute the global KL and dose, retaining the native autograd path only."""
        mesh = get_abstract_mesh()
        cp = mesh.shape["context"]
        rows = P(_BATCH_AXES)
        sequence = P(_BATCH_AXES, "context" if cp > 1 else None)
        scores = jax.shard_map(
            lambda *args: self._scores(*args, cp=cp),
            mesh=mesh,
            in_specs=(sequence, sequence, P(), rows, rows),
            out_specs=sequence,
        )(
            hidden,
            jax.lax.stop_gradient(teachers),
            reshard(jax.lax.stop_gradient(head), P()),
            reshard(tokens, rows),
            views.sample,
        )
        signed = reshard(views.sample.weights, sequence)
        active = jnp.abs(signed)
        total = jnp.sum(weights)
        denominator = jnp.where(total > 0, total, 1.0)
        stats = {
            "supervised_mass": total,
            "positive_mass": jnp.sum(jnp.maximum(signed, 0)),
            "active_fraction": jnp.sum(active) / denominator,
            "window_fraction": jnp.mean(views.sample.counts.astype(jnp.float32)) / self.plan.windows,
        }
        early = jnp.arange(self.plan.labels) < EARLY
        early = reshard(jnp.tile(early, self.plan.windows)[None, :], P(None, sequence[1]))
        for name, selected in (
            ("active", active),
            ("noncopy", active * ~reshard(views.copied, sequence)),
            ("early", active * early),
            ("later", active * ~early),
        ):
            mass = jnp.sum(selected)
            stats[f"{name}_mass"] = mass
            prefix = "" if name == "active" else name + "_"
            for metric, values in scores._asdict().items():
                stats[prefix + metric] = jnp.sum(selected * values) / jnp.where(mass > 0, mass, 1.0)

        if self.mode == Teacher.AUDIT:
            # Keep the zero replicated on device for donation alongside offloaded moments.
            return reshard(jnp.zeros((), jnp.float32), P()), stats
        return self.strength * jnp.sum(active * scores.kl) / denominator, stats

    def __call__(
        self, model: Transformer, hidden: jax.Array, tokens: jax.Array, loss_weight: jax.Array, mask: AttentionMask
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        mesh = get_abstract_mesh()
        if mesh.shape["model"] != 1 or self.plan.windows % mesh.shape["context"]:
            raise ValueError("Use a replicated vocabulary and a whole number of teacher pairs per context shard")
        if not mask.is_causal or mask.segment_ids is None or not model.config.report_capacity_overflow:
            raise ValueError("Use causal document masks and report expert overflow")
        spec = P(_BATCH_AXES)
        views = jax.shard_map(self.prepare, mesh=mesh, in_specs=(spec,) * 3, out_specs=spec)(
            reshard(tokens, spec), reshard(mask.segment_ids[0], spec), reshard(loss_weight, spec)
        )
        detached = jax.lax.stop_gradient(model)
        teachers, router = detached(views.tokens, mask=AttentionMask.causal().with_segment_ids(views.segments))
        extra, stats = self.terms(hidden, teachers, detached.output_proj, tokens, loss_weight, views)
        valid = jnp.sum(router["routing_counts_per_layer"].astype(jnp.float32), axis=-1)
        dropped = router["capacity_overflow_per_layer"].astype(jnp.float32)
        stats["teacher_overflow_rate_mean"] = jnp.mean(dropped / jnp.maximum(valid, 1.0))
        stats["teacher_drop_fraction"] = jnp.sum(dropped) / jnp.maximum(jnp.sum(valid), 1.0)
        return extra, stats
