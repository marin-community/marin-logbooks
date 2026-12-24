# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Score a four-save direct 262K mean shrunk toward its own 65K handoff.

    uv run python -m logbooks.169-mochiko-context.handoff_mean \
        --stage ctx262k --size d768 --parent-checkpoint "$PARENT" \
        --checkpoint "$LAST" --steps 11684 11692 11708 11740 --scope all \
        --qk 1.48 --log-scale 16384 .2 1 --corpus "$PANEL" --out "$OUT"

The handoff supplies 1/4 of the weights and each corrected save supplies 3/16.
With --scope preserve-global, global Q/K/V/O alone retain the uniform mean.
With --scope boost-global these projections move 1.5 times as far from
the handoff as the uniform mean. Local projections retain the 1/4 blend.
The combined model uses one native forward per history.
"""

import argparse
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer, _long_layer_schedule
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

from .direct_262 import BUDGETS, DIRECT_END, LONG_TARGETS, PILOTS
from .direct_262 import SAVES as DIRECT_SAVES
from .history_transfer import _combine
from .interpolate import Endpoint, score_variant
from .matched_continuation import D2048_65K_VERSION, DIRECT_65K
from .mean_262 import EARLY
from .mean_262 import WINDOWS as MEAN_WINDOWS
from .native import COMPUTE_POLICY
from .temporal_mean import SAVES, TemporalMean, _finish, stream_groups
from .temporal_mean import parse_args as parse_mean_args

PARENT_WEIGHT = 0.25
GLOBAL_BOOST = 1.5
WINDOWS = {
    **{(size, 64): EARLY for size in PILOTS},
    **{(size, BUDGETS[size]): saves[-SAVES:] for size, saves in DIRECT_SAVES.items() if size != "d2048"},
    **{("d2048", t): MEAN_WINDOWS["d2048", t] for t in LONG_TARGETS[1:]},
}


class Scope(StrEnum):
    ALL = "all"
    PRESERVE_GLOBAL = "preserve-global"
    BOOST_GLOBAL = "boost-global"


def _check_lineage(parent: str, last: str, steps: list[int]) -> None:
    root, run, version, _, _ = last.rsplit("/", 4)
    sizes = {name: size for size, name in PILOTS.items()} | {DIRECT_END: "d2048"}
    if run not in sizes or version != D2048_65K_VERSION:
        raise ValueError("Expected a registered direct 262K trajectory")
    size = sizes[run]
    name, start = DIRECT_65K[size]
    if parent != f"{root}/{name.removeprefix('grug/')}/{version}/checkpoints/step-{start}":
        raise ValueError("Expected this trajectory's direct 65K handoff")
    offsets = tuple(step - start for step in steps)
    if WINDOWS.get((size, offsets[-1])) != offsets:
        raise ValueError("Expected a registered direct four-save window")


def _projections(model: Transformer):
    attn = model.stacked_blocks.stacked.attn
    return attn.w_q, attn.w_k, attn.w_v, attn.w_o


@jax.jit
def _mix_projection(parent: jax.Array, total: jax.Array, mask: jax.Array, displacement: float) -> jax.Array:
    # Select FP32 sums before the single division and compute-precision cast.
    local = PARENT_WEIGHT * SAVES * parent + (1 - PARENT_WEIGHT) * total
    global_sum = (1 - displacement) * SAVES * parent + displacement * total
    return _finish(jnp.where(mask, global_sum, local))


@dataclass(frozen=True)
class HandoffMean:
    """Combine an exact direct window and handoff in FP32 with one final compute cast."""

    parent: Endpoint
    mean: TemporalMean
    scope: Scope

    def __post_init__(self):
        _check_lineage(self.parent.path, self.mean.sources[-1].path, self.mean.steps)
        if self.parent.placement != self.mean.sources[0].placement:
            raise ValueError("Different routed expert orders at handoff and mean")
        if any(not s.metadata_digest or not s.weights for s in self.sources):
            raise ValueError("Every endpoint needs a pinned manifest identity and weight path")

    @property
    def sources(self) -> tuple[Endpoint, ...]:
        return (self.parent, *self.mean.sources)

    def metadata(self) -> dict:
        """Bind the scope, ordered manifests and coefficients to the model identity."""
        identity = dict(
            parent_source=asdict(self.parent),
            temporal_sources=[asdict(s) for s in self.mean.sources],
            temporal_steps=self.mean.steps,
            parent_weight=PARENT_WEIGHT,
            temporal_weights=[(1 - PARENT_WEIGHT) / SAVES] * SAVES,
            scope=self.scope.value,
            accumulation_dtype="float32",
            compute_dtype=jnp.dtype(COMPUTE_POLICY.compute_dtype).name,
        )
        if self.scope == Scope.BOOST_GLOBAL:
            identity["global_displacement"] = GLOBAL_BOOST
        return dict(checkpoint=f"handoff_mean:{digest(identity)}", **identity)

    def _group(self, template: Transformer, mesh: jax.sharding.Mesh) -> Transformer:
        total = self.mean.sum_group(template, mesh, require_fp32=True)
        parent = self.parent.read(template, mesh)
        if any(x.dtype != jnp.float32 for x in jax.tree.leaves(parent)):
            raise ValueError(f"Expected authoritative FP32 weights at {self.parent.path}")
        # _combine divides both terms by SAVES. The handoff is a single checkpoint.
        mix = partial(_combine, coefficient=PARENT_WEIGHT * SAVES, strength=1 - PARENT_WEIGHT)
        if self.scope == Scope.ALL or template.stacked_blocks.stacked.attn.w_q is None:
            return jax.block_until_ready(jax.tree.map(mix, parent, total))
        # Route only the four stacked attention matrices to the layer-aware mix.
        # This tree holds functions, so each group still has only one output buffer.
        functions = jax.tree.map(lambda _: mix, template)
        cfg = template.config
        mask = _long_layer_schedule(cfg.num_layers, cfg.global_every)[:, None, None]
        displacement = GLOBAL_BOOST if self.scope == Scope.BOOST_GLOBAL else 1.0
        project = partial(_mix_projection, mask=mask, displacement=displacement)
        functions = eqx.tree_at(_projections, functions, replace_fn=lambda _: project)
        result = jax.tree.map(lambda fn, p, s: fn(p, s), functions, parent, total)
        return jax.block_until_ready(result)

    def load(self, checkpoint: str, config: GrugModelConfig, mesh: jax.sharding.Mesh) -> Transformer:
        """Restore corrected masters while keeping one expert matrix group live at a time."""
        return stream_groups(checkpoint, config, mesh, self.sources, self._group)


def checkpoint_id(row: dict) -> str:
    """Verify manifests, physical save ownership, coefficients and scope offline."""
    mean = TemporalMean(tuple(Endpoint(**s) for s in row["temporal_sources"]))
    expected = HandoffMean(Endpoint(**row["parent_source"]), mean, Scope(row["scope"])).metadata()
    if any(row.get(key) != value for key, value in expected.items()) or row.get("global_displacement") != expected.get(
        "global_displacement"
    ):
        raise ValueError("Inconsistent handoff mean metadata")
    return expected["checkpoint"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Require a registered direct mean and its exact 65K parent."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--parent-checkpoint", required=True)
    parser.add_argument("--scope", required=True, type=Scope, choices=list(Scope))
    args = parse_mean_args(argv, parser=parser)
    if args.stage != "ctx262k" or args.counts is not None:
        parser.error("Use native --stage ctx262k without count corrections")
    args.parent_checkpoint = args.parent_checkpoint.rstrip("/")
    try:
        _check_lineage(args.parent_checkpoint, args.checkpoint, args.steps)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main():
    args = parse_args()
    configure_coreweave_s3()
    mean = TemporalMean(tuple(Endpoint.open(path) for path in args.source_paths))
    model = HandoffMean(Endpoint.open(args.parent_checkpoint), mean, args.scope)
    score_variant(args, load_weights=model.load, provenance=model.metadata())


if __name__ == "__main__":
    main()
