# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Score a single model along the direction from reset training to full-history training.

    uv run python -m logbooks.169-mochiko-context.history_contrast \
        --stage ctx262k --size d768 --checkpoint "$LAST_FULL" \
        --steps 11684 11692 11708 11740 --strength 1.5 \
        --qk 1.48 --log-scale 16384 .2 1 --corpus "$PANEL" --out "$OUT"

The four absolute steps must match updates 8/16/32/64 or 16/32/64/128
of both registered runs. The cut run uses identical rows with extra history
boundaries every 65,536 tokens. Combine corrected FP32 means as
(1 - strength) * cut + strength * full before casting for native inference.
The resulting single forward pass uses weights from two training runs.
"""

import argparse
from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

from .chunk_boundary import CUT_PILOTS
from .direct_262 import PILOTS
from .interpolate import Endpoint, Scope, score_variant
from .mean_262 import EARLY, MIDDLE
from .native import COMPUTE_POLICY
from .temporal_mean import SAVES, TemporalMean, _source_paths, stream_groups
from .temporal_mean import parse_args as parse_mean_args
from .train import DIRECT_65K

STRENGTHS = (0.5, 1.25, 1.5, 2.0)


def _cut_paths(last_full: str, steps: list[int]) -> tuple[str, ...]:
    root, run, version, _, suffix = last_full.rsplit("/", 4)
    size = next((size for size in CUT_PILOTS if PILOTS[size] == run), None)
    if size is None:
        raise ValueError("Expected a registered direct 262K full-history run with a cut control")
    offsets = tuple(t - DIRECT_65K[size][1] for t in steps)
    if offsets not in (EARLY, MIDDLE):
        raise ValueError("Expected the paired 8/16/32/64 or 16/32/64/128 window")
    return _source_paths(f"{root}/{CUT_PILOTS[size]}/{version}/checkpoints/{suffix}", steps)


@jax.jit
def _combine(cut_sum: jax.Array, full_sum: jax.Array, strength: float) -> jax.Array:
    gamma = jnp.float32(strength)
    mixed = (1 - gamma) * (cut_sum / SAVES) + gamma * (full_sum / SAVES)
    return COMPUTE_POLICY.cast_to_compute(mixed)


@dataclass(frozen=True)
class HistoryContrast:
    """Combine two paired four-save windows from the same direct 65K parent."""

    full: TemporalMean
    cut: TemporalMean
    strength: float

    def __post_init__(self):
        if self.strength not in (0.0, 1.0, *STRENGTHS):
            raise ValueError("Unregistered history contrast strength")
        expected = _cut_paths(self.full.sources[-1].path, self.full.steps)
        if tuple(s.path for s in self.cut.sources) != expected:
            raise ValueError("Cut saves must match the full run's size, version, root and steps")
        if self.cut.sources[0].placement != self.full.sources[0].placement:
            raise ValueError("Full and cut runs have different routed expert orders")
        if any(not s.metadata_digest or not s.weights for s in (*self.full.sources, *self.cut.sources)):
            raise ValueError("Every endpoint needs a pinned manifest identity and weight path")

    def metadata(self) -> dict:
        """Identify every endpoint and its signed coefficient on each scored row."""
        gamma = float(self.strength)
        identity = dict(
            strength=gamma,
            temporal_steps=self.full.steps,
            full_sources=[asdict(s) for s in self.full.sources],
            cut_sources=[asdict(s) for s in self.cut.sources],
            full_weights=[gamma / SAVES] * SAVES,
            cut_weights=[(1 - gamma) / SAVES] * SAVES,
            scope=Scope.ALL.value,
            accumulation_dtype="float32",
            compute_dtype=jnp.dtype(COMPUTE_POLICY.compute_dtype).name,
        )
        return dict(checkpoint=f"history_contrast:{digest(identity)}", **identity)

    def _group(self, template: Transformer, mesh: jax.sharding.Mesh) -> Transformer:
        # Keep the cut sum while adding the full donors, then release both before the next group.
        cut = self.cut.sum_group(template, mesh, require_fp32=True)
        full = self.full.sum_group(template, mesh, require_fp32=True)
        return jax.block_until_ready(jax.tree.map(lambda a, b: _combine(a, b, self.strength), cut, full))

    def load(self, checkpoint: str, config: GrugModelConfig, mesh: jax.sharding.Mesh) -> Transformer:
        """Validate all eight saves and stream the model one expert matrix at a time."""
        return stream_groups(checkpoint, config, mesh, (*self.cut.sources, *self.full.sources), self._group)


def checkpoint_id(row: dict) -> str:
    """Validate a score's ordered source paths, mean weights and digest offline."""
    full = TemporalMean(tuple(Endpoint(**source) for source in row["full_sources"]))
    cut = TemporalMean(tuple(Endpoint(**source) for source in row["cut_sources"]))
    expected = HistoryContrast(full, cut, row["strength"]).metadata()
    if any(row.get(key) != value for key, value in expected.items()):
        raise ValueError("Inconsistent history contrast metadata")
    return expected["checkpoint"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--strength", type=float, required=True, choices=STRENGTHS)
    args = parse_mean_args(argv, parser=parser)
    if args.stage != "ctx262k":
        parser.error("Use --stage ctx262k for the full and cut trajectories")
    try:
        args.cut_paths = _cut_paths(args.checkpoint, args.steps)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main():
    args = parse_args()
    configure_coreweave_s3()
    full = TemporalMean(tuple(Endpoint.open(path) for path in args.source_paths))
    cut = TemporalMean(tuple(Endpoint.open(path) for path in args.cut_paths))
    contrast = HistoryContrast(full, cut, args.strength)
    score_variant(args, load_weights=contrast.load, provenance=contrast.metadata(), counts=args.counts)


if __name__ == "__main__":
    main()
