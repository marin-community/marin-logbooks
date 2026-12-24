# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Transfer the direction of longer-history training onto a 65K continuation.

    uv run python -m logbooks.169-mochiko-context.history_transfer \
        --stage ctx262k --size d768 --checkpoint "$LAST_FULL" \
        --steps 11684 11692 11708 11740 --anchor cut --strength .5 \
        --qk 1.48 --log-scale 16384 .2 1 --corpus "$PANEL" --out "$OUT"

Score matched + strength * (full - anchor) in one native forward. Each term
is a corrected FP32 mean over four saves. Both 262K trajectories use the same
training rows, with extra 65K boundaries on the cut arm. Each matched 65K
save rounds to the nearest update by analytic training FLOPs. The cut anchor
uses three training trajectories. The matched anchor uses two.
"""

import argparse
from dataclasses import asdict, dataclass
from functools import partial

import jax
import jax.numpy as jnp
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

from .direct_262 import PILOTS
from .history_contrast import _cut_paths
from .interpolate import Endpoint, Scope, score_variant
from .matched_continuation import MATCHED_PILOTS, offsets
from .mean_262 import EARLY
from .native import COMPUTE_POLICY
from .temporal_mean import SAVES, TemporalMean, stream_groups
from .temporal_mean import parse_args as parse_mean_args
from .train import DIRECT_65K

STRENGTHS = (0.25, 0.5, 0.75, 1.0, 1.5)


def _windows(last_full: str, steps: list[int]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    # Both anchors share the exact registered history-contrast windows.
    cut = _cut_paths(last_full, steps)
    root, run, version, _, _ = last_full.rsplit("/", 4)
    size = next(size for size, name in PILOTS.items() if name == run)
    origin = DIRECT_65K[size][1]
    first = 0 if steps[0] == origin + EARLY[0] else 1
    directory = f"{root}/{MATCHED_PILOTS[size]}/{version}/checkpoints"
    matched = tuple(f"{directory}/step-{origin + t}" for t in offsets(size)[first : first + SAVES])
    return matched, cut


@partial(jax.jit, donate_argnums=(0,))
def _subtract(full: jax.Array, cut: jax.Array) -> jax.Array:
    return full - cut


@jax.jit
def _combine(matched: jax.Array, direction: jax.Array, coefficient: float, strength: float) -> jax.Array:
    mixed = jnp.float32(coefficient) * matched + jnp.float32(strength) * direction
    return COMPUTE_POLICY.cast_to_compute(mixed / SAVES)


@dataclass(frozen=True)
class HistoryTransfer:
    """Apply a signed whole-model update from matched four-save trajectories."""

    full: TemporalMean
    matched: TemporalMean
    cut: TemporalMean | None
    strength: float

    def __post_init__(self):
        if self.strength not in STRENGTHS:
            raise ValueError("Unregistered transfer strength")
        matched, cut = _windows(self.full.sources[-1].path, self.full.steps)
        if tuple(s.path for s in self.matched.sources) != matched:
            raise ValueError("Wrong FLOP-matched 65K window")
        if self.cut and tuple(s.path for s in self.cut.sources) != cut:
            raise ValueError("Wrong 262K cut control window")
        if len({s.placement for s in self.sources}) != 1:
            raise ValueError("Different routed expert orders across training arms")
        if any(not s.metadata_digest or not s.weights for s in self.sources):
            raise ValueError("Every endpoint needs a pinned manifest identity and weight path")

    @property
    def sources(self) -> tuple[Endpoint, ...]:
        return self.matched.sources + (self.cut.sources if self.cut else ()) + self.full.sources

    @property
    def matched_coefficient(self) -> float:
        return 1.0 if self.cut else 1.0 - self.strength

    def metadata(self) -> dict:
        """Bind each model identity to all manifests, windows and signed weights."""
        gamma = float(self.strength)
        identity = dict(
            anchor="cut" if self.cut else "matched",
            strength=gamma,
            temporal_steps=self.full.steps,
            matched_steps=self.matched.steps,
            full_sources=[asdict(s) for s in self.full.sources],
            matched_sources=[asdict(s) for s in self.matched.sources],
            cut_sources=[asdict(s) for s in self.cut.sources] if self.cut else [],
            full_weights=[gamma / SAVES] * SAVES,
            matched_weights=[self.matched_coefficient / SAVES] * SAVES,
            cut_weights=[-gamma / SAVES] * SAVES if self.cut else [],
            scope=Scope.ALL.value,
            accumulation_dtype="float32",
            compute_dtype=jnp.dtype(COMPUTE_POLICY.compute_dtype).name,
        )
        return dict(checkpoint=f"history_transfer:{digest(identity)}", **identity)

    def _group(self, template: Transformer, mesh: jax.sharding.Mesh) -> Transformer:
        direction = self.full.sum_group(template, mesh, require_fp32=True)
        if self.cut:
            # Donate the full sum and release the cut sum before reading matched.
            cut = self.cut.sum_group(template, mesh, require_fp32=True)
            direction = jax.block_until_ready(jax.tree.map(_subtract, direction, cut))
            del cut
        matched = self.matched.sum_group(template, mesh, require_fp32=True)
        combine = partial(_combine, coefficient=self.matched_coefficient, strength=self.strength)
        return jax.block_until_ready(jax.tree.map(combine, matched, direction))

    def load(self, checkpoint: str, config: GrugModelConfig, mesh: jax.sharding.Mesh) -> Transformer:
        """Stream each source once per group, casting only the final result."""
        return stream_groups(checkpoint, config, mesh, self.sources, self._group)


def checkpoint_id(row: dict) -> str:
    """Validate the ordered source manifests, coefficients and score identity offline."""
    full = TemporalMean(tuple(Endpoint(**s) for s in row["full_sources"]))
    matched = TemporalMean(tuple(Endpoint(**s) for s in row["matched_sources"]))
    cut = TemporalMean(tuple(Endpoint(**s) for s in row["cut_sources"])) if row["cut_sources"] else None
    expected = HistoryTransfer(full, matched, cut, row["strength"]).metadata()
    if any(row.get(key) != value for key, value in expected.items()):
        raise ValueError("Inconsistent history transfer metadata")
    return expected["checkpoint"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Resolve the matched 65K and optional cut saves from the direct 262K window."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--anchor", required=True, choices=("cut", "matched"))
    parser.add_argument("--strength", required=True, type=float, choices=STRENGTHS)
    args = parse_mean_args(argv, parser=parser)
    if args.stage != "ctx262k":
        parser.error("Use --stage ctx262k for the full trajectory")
    try:
        args.matched_paths, cut = _windows(args.checkpoint, args.steps)
    except ValueError as exc:
        parser.error(str(exc))
    args.cut_paths = cut if args.anchor == "cut" else ()
    return args


def main():
    args = parse_args()
    configure_coreweave_s3()
    full = TemporalMean(tuple(Endpoint.open(path) for path in args.source_paths))
    matched = TemporalMean(tuple(Endpoint.open(path) for path in args.matched_paths))
    cut = TemporalMean(tuple(Endpoint.open(path) for path in args.cut_paths)) if args.cut_paths else None
    transfer = HistoryTransfer(full, matched, cut, args.strength)
    score_variant(args, load_weights=transfer.load, provenance=transfer.metadata(), counts=args.counts)


if __name__ == "__main__":
    main()
