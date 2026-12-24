# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Change distant attention mass in frozen 262K temporal means.

Use the temporal_mean command with --sharp-mass intensify, suppress or audit.
For each query/head, p is the mass on keys older than the most recent 65,536.
The share of squared probabilities on those keys is p2. If p2 > p, move
mass toward (intensify) or away from (suppress) that region. Both preserve
the relative weights within each region. Audit evaluates the same reads,
checks the kernel normalizer units and returns the native output.
"""

import argparse
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from functools import partial, wraps

import jax
import jax.numpy as jnp
import numpy as np
from levanter.grug.attention import _fa4_cute
from levanter.grug.attention._fa4_cute_backend import segmented_flash_attention_forward
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

from . import temporal_mean
from .interpolate import Endpoint, score_variant
from .measure import scoring_parser

WINDOW = 65_536
POWER = 2
FLOOR = 1 / 16


class MassMode(StrEnum):
    AUDIT = "audit"
    INTENSIFY = "intensify"
    SUPPRESS = "suppress"


STRENGTH = {MassMode.AUDIT: 0.0, MassMode.INTENSIFY: 0.5, MassMode.SUPPRESS: -0.5}


def _distant_mass(full: jax.Array, recent: jax.Array) -> jax.Array:
    # CuTe's segmented forward converts the base-2 accumulator to nats
    # in normalize_softmax_and_store_lse. Small positive drift means zero mass.
    return -jnp.expm1(jnp.minimum(recent - full, 0.0))


@dataclass(frozen=True)
class SharpMass:
    """Apply the inference rule inside the existing batch-sharded FA4 forward."""

    mode: MassMode
    window: int = WINDOW

    def __post_init__(self):
        if not isinstance(self.mode, MassMode) or self.window < 1:
            raise ValueError("Sharp mass needs a mode and a positive window")

    def metadata(self) -> dict:
        recipe = dict(
            sharp_mass=self.mode.value,
            sharp_mass_rule="distant-squared-share-v1",
            sharp_mass_window=self.window,
            sharp_mass_power=POWER,
            sharp_mass_strength=STRENGTH[self.mode],
            sharp_mass_floor=FLOOR,
        )
        return dict(**recipe, adapter_sha256=digest(recipe))

    def attend(self, q, k, v, lower, valid, *, read, softmax_scale: float, q_offset):
        """Process a local shard of complete rows. The original XSA and gate follow this call."""
        if q.shape[1] != k.shape[1]:
            raise ValueError("Sharp mass requires complete rows without context sharding")
        full, normalizer = read(q, k, v, lower, valid, softmax_scale=softmax_scale, q_offset=q_offset)
        if q.shape[1] <= self.window:
            return full

        # The first W positions cannot have distant keys. Query i of the
        # remaining slice sees keys through i+W, so its recent window starts
        # at i+1. Local layers already have tighter lower bounds.
        start = lower[:, self.window :]
        keep = valid[:, self.window :]
        cutoff = jnp.arange(1, start.shape[1] + 1, dtype=jnp.int32)[None, :]
        active = keep & (start < cutoff)

        def mix():
            tail = q[:, self.window :]
            offset = q_offset + self.window
            # Leave FA4's tile-skip hints intact on invalid positions.
            bounded = jnp.where(active, cutoff, start)

            def extra(bounds, power):
                return read(tail, k, v, bounds, keep, softmax_scale=power * softmax_scale, q_offset=offset)

            recent, lr = extra(bounded, 1)
            _, lf2 = extra(start, POWER)
            _, lr2 = extra(bounded, POWER)
            lf = normalizer[:, :, self.window :]
            p = _distant_mass(lf, lr)
            p2 = _distant_mass(lf2, lr2)
            gain = jnp.clip((p2 - p) / jnp.maximum(p, FLOOR), 0.0, 1.0)
            base = full[:, self.window :]
            if self.mode == MassMode.AUDIT:
                # Consume the extra reads at zero strength. Nonfinite active
                # outputs fail the ordinary scorer's finite loss checks.
                ok = jnp.isfinite(lf) & jnp.isfinite(lr) & jnp.isfinite(lf2) & jnp.isfinite(lr2)
                ok = ok.swapaxes(1, 2)[..., None] & jnp.isfinite(recent)
                adjusted = jnp.where(ok, base, jnp.nan)
            else:
                alpha = STRENGTH[self.mode] * gain.swapaxes(1, 2)[..., None]
                current = base.astype(jnp.float32)
                adjusted = (current + alpha * (current - recent.astype(jnp.float32))).astype(base.dtype)
            changed = jnp.where(active[..., None, None], adjusted, base)
            return jnp.concatenate((full[:, : self.window], changed), axis=1)

        return jax.lax.cond(jnp.any(active), mix, lambda: full)

    @contextmanager
    def patch(self, *, read=segmented_flash_attention_forward) -> Iterator[None]:
        """Intercept inference after FA4 layout selection, restoring the native path on exit."""
        native = _fa4_cute.fa4_cute_attention_forward

        @wraps(native)
        def forward(q, k, v, lower_bounds, valid, *, sm_scale=None, kernel_config, q_offset):
            if q.shape[1] <= self.window:
                return native(
                    q, k, v, lower_bounds, valid, sm_scale=sm_scale, kernel_config=kernel_config, q_offset=q_offset
                )
            return self.attend(
                q,
                k,
                v,
                lower_bounds,
                valid,
                read=partial(read, kernel_config=kernel_config),
                softmax_scale=q.shape[-1] ** -0.5 if sm_scale is None else sm_scale,
                q_offset=q_offset,
            )

        jax.clear_caches()
        _fa4_cute.fa4_cute_attention_forward = forward
        try:
            yield
        finally:
            _fa4_cute.fa4_cute_attention_forward = native
            jax.clear_caches()


def _check_normalizers(config, read):
    """Verify offsets and both natural-log normalizers with one known matching key."""
    length = 128
    dim = config.inferred_head_dim
    q = jnp.zeros((1, length, config.num_heads, dim), jnp.bfloat16).at[..., 0].set(2)
    k = jnp.zeros((1, 2 * length, config.stored_kv_heads, dim), jnp.bfloat16).at[:, 0, :, 0].set(8)
    lower = jnp.zeros((1, length), jnp.int32)
    for power in (1, POWER):
        scale = power / math.sqrt(dim)
        _, lse = read(q, k, k, lower, lower == 0, softmax_scale=scale, q_offset=jnp.array([length], jnp.int32))
        expected = np.log(np.arange(length, 2 * length) + np.exp(16 * scale))
        error = float(np.max(np.abs(np.asarray(lse) - expected)))
        if not math.isfinite(error) or error > 1e-4:
            raise ValueError(f"FA4 causal log-normalizer error {error} nats for power {power}")
        print("FA4 power", power, "maximum log-normalizer error in nats", error, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Use the existing mean validation and require inherited 262K attention."""
    parser = scoring_parser(__doc__)
    parser.allow_abbrev = False
    parser.add_argument("--sharp-mass", type=MassMode, choices=list(MassMode), required=True)
    args = temporal_mean.parse_args(argv, parser=parser)
    if args.stage != "ctx262k" or args.counts is not None or args.tail_slope is not None:
        parser.error("Sharp mass requires ordinary ctx262k four-save means with inherited attention")
    return args


def main():
    args = parse_args()
    configure_coreweave_s3()
    mean = temporal_mean.TemporalMean(tuple(Endpoint.open(path) for path in args.source_paths))
    rule = SharpMass(args.sharp_mass)

    def load(checkpoint, config, mesh):
        if config.attention_implementation != "gpu_fa4_cute" or mesh.shape["context"] != 1:
            raise ValueError("Sharp mass requires the batch-sharded gpu_fa4_cute evaluation backend")
        if not 0 < config.sliding_window <= rule.window:
            raise ValueError("Local attention must fit inside the protected window")
        if rule.mode == MassMode.AUDIT:
            kernel = _fa4_cute._segmented_kernel_config(config.inferred_head_dim)
            _check_normalizers(config, partial(segmented_flash_attention_forward, kernel_config=kernel))
        return mean.load(checkpoint, config, mesh)

    with rule.patch():
        score_variant(args, load_weights=load, provenance={**mean.metadata(), **rule.metadata()})


if __name__ == "__main__":
    main()
