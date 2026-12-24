# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Move half of the endpoint's weight to the 65K handoff in an aligned four-save mean.

    uv run python -m logbooks.169-mochiko-context.switch_weight \
        --stage ctx262k --size d1536 --checkpoint "$SPLIT_END" \
        --steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .2 1 \
        --corpus "$PANEL" --out "$OUT"

For the matched control, use its endpoint and steps 92472 92513 92595 92758.
Use the same scoring arguments as temporal_mean for each arm. Both weights
and source manifests are pinned on each score. A single forward pass uses
the weighted model after applying each save's pending router bias.
"""

import argparse
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

from .interpolate import Endpoint, score_variant
from .matched_continuation import DIRECT_65K, MATCHED_PILOTS, offsets
from .native import COMPUTE_POLICY
from .split_plan import FRACTIONAL_MATCHED, FRACTIONAL_SPLIT, SPLIT_PILOTS, fractional_steps
from .temporal_mean import TemporalMean, aligned_split_steps, stream_groups
from .temporal_mean import parse_args as parse_mean_args

WEIGHTS = (1 / 4, 1 / 4, 3 / 8, 1 / 8)


def _windows() -> set[tuple[str, tuple[int, ...]]]:
    windows = set()
    for (size, target), pilot in SPLIT_PILOTS.items():
        saves = offsets(size)[:4] if target == 64 else offsets(size)[1:]
        windows.add((MATCHED_PILOTS[size], tuple(DIRECT_65K[size][1] + u for u in saves)))
        windows.add((pilot, aligned_split_steps(size, target)))
    for size, pilot in FRACTIONAL_SPLIT.items():
        windows.add((FRACTIONAL_MATCHED[size], fractional_steps(size, split=False)))
        windows.add((pilot, fractional_steps(size, split=True)))
    return windows


WINDOWS = _windows()


def _check_window(last: str, steps: list[int]) -> None:
    if (last.rsplit("/", 4)[1], tuple(steps)) not in WINDOWS:
        raise ValueError("Expected an aligned delayed switch or its matched 65K control")


@partial(jax.jit, donate_argnums=(0,))
def _add(total: jax.Array, donor: jax.Array, weight: float) -> jax.Array:
    return total + donor.astype(jnp.float32) * jnp.float32(weight)


@dataclass(frozen=True)
class SwitchWeight:
    """Stream an aligned trajectory with extra weight on its third save."""

    mean: TemporalMean

    def __post_init__(self):
        _check_window(self.mean.sources[-1].path, self.mean.steps)
        if any(not s.metadata_digest or not s.weights for s in self.mean.sources):
            raise ValueError("Every source needs a pinned manifest and weight path")

    def metadata(self) -> dict:
        """Retain the equal mean's ordered source manifests and identify the changed weights."""
        identity = self.mean.metadata()
        del identity["checkpoint"]
        identity["temporal_weights"] = list(WEIGHTS)
        return dict(checkpoint=f"switch_weight:{digest(identity)}", **identity)

    def _group(self, template: Transformer, mesh: jax.sharding.Mesh) -> Transformer:
        first, *others = self.mean.sources
        total = jax.tree.map(lambda x: x.astype(jnp.float32) * WEIGHTS[0], first.read(template, mesh))
        total = jax.block_until_ready(total)
        for source, weight in zip(others, WEIGHTS[1:], strict=True):
            add = partial(_add, weight=weight)
            total = jax.block_until_ready(jax.tree.map(add, total, source.read(template, mesh)))
        return jax.block_until_ready(COMPUTE_POLICY.cast_to_compute(total))

    def load(self, checkpoint: str, config: GrugModelConfig, mesh: jax.sharding.Mesh) -> Transformer:
        """Validate all four checkpoints and cast each accumulated FP32 group once."""
        return stream_groups(checkpoint, config, mesh, self.mean.sources, self._group)


def checkpoint_id(row: dict) -> str:
    """Check the complete ordered trajectory, weights and identity offline."""
    mean = TemporalMean(tuple(Endpoint(**s) for s in row.get("temporal_sources", ())))
    expected = SwitchWeight(mean).metadata()
    if any(row.get(k) != v for k, v in expected.items()):
        raise ValueError("Inconsistent switch weight metadata")
    return expected["checkpoint"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Resolve the registered aligned window before accessing checkpoint storage."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    args = parse_mean_args(argv, parser=parser)
    if args.stage != "ctx262k":
        parser.error("Use --stage ctx262k for both the switch and matched controls")
    try:
        _check_window(args.checkpoint, args.steps)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main():
    args = parse_args()
    configure_coreweave_s3()
    weighted = SwitchWeight(TemporalMean(tuple(Endpoint.open(path) for path in args.source_paths)))
    score_variant(args, load_weights=weighted.load, provenance=weighted.metadata(), counts=args.counts)


if __name__ == "__main__":
    main()
