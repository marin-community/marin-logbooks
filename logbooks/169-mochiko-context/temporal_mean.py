# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score the uniform FP32 mean of four saves from a single 65K training run.

Use measure's --stage ctx65k --size ... --checkpoint LAST and supply --steps
with four increasing absolute checkpoint steps, ending at LAST. Supply the
same --qk and --log-scale as the single-checkpoint evaluation. This probe
uses existing decaying-rate runs, so it differs from Constant-Last4.
Add --history-guard 0 --similarity-scale 16 --token-losses for policy_comparison.
"""

import argparse
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
from levanter.utils.jax_utils import leaf_key_paths
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_16K, LCE_65K, LogScaling
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import H100_LADDER_SIZES
from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.weights import validate_checkpoint_metadata

from .horizon import PILOT, _handoff
from .interpolate import Endpoint, Scope, parse_variant_args, score_variant
from .native import COMPUTE_POLICY

SAVES = 4
GROWING = LogScaling(LCE_16K.seq_len, 0.20, 1.0)
EARLY = LogScaling(5632, 0.113, 1.0)


@partial(jax.jit, donate_argnums=(0,))
def _add(total: jax.Array, donor: jax.Array) -> jax.Array:
    return total + donor.astype(jnp.float32)


@jax.jit
def _finish(total: jax.Array) -> jax.Array:
    return COMPUTE_POLICY.cast_to_compute(total / SAVES)


@dataclass(frozen=True)
class TemporalMean:
    """Stream the whole model in groups, keeping only the averaged weights for inference."""

    sources: tuple[Endpoint, ...]

    def __post_init__(self):
        parents = {source.path.rsplit("/", 1)[0] for source in self.sources}
        if len(self.sources) != SAVES or len(parents) != 1:
            raise ValueError("Expected four saves of one run")
        if any(not re.search(r"/checkpoints/step-[1-9]\d*$", source.path) for source in self.sources):
            raise ValueError("Expected permanent step paths")
        if self.steps != sorted(set(self.steps)):
            raise ValueError("Checkpoint steps must increase strictly")
        if len({source.placement for source in self.sources}) != 1:
            raise ValueError("The checkpoints have different routed expert orders")

    @property
    def steps(self) -> list[int]:
        return [int(source.path.rsplit("-", 1)[1]) for source in self.sources]

    def metadata(self) -> dict:
        """Give every ordered set of source metadata and weight paths its own score identity."""
        identity = dict(
            temporal_sources=[asdict(source) for source in self.sources],
            temporal_steps=self.steps,
            temporal_weights=[1 / SAVES] * SAVES,
            scope=Scope.ALL.value,
            accumulation_dtype="float32",
            compute_dtype=jnp.dtype(COMPUTE_POLICY.compute_dtype).name,
        )
        return dict(checkpoint=f"temporal_mean:{digest(identity)}", **identity)

    def _group(self, template: Transformer, mesh: jax.sharding.Mesh) -> Transformer:
        total = jax.tree.map(lambda x: x.astype(jnp.float32), self.sources[0].read(template, mesh))
        # Donating the accumulator and waiting after each addition limits live
        # FP32 buffers to the running sum and the current donor.
        for source in self.sources[1:]:
            total = jax.block_until_ready(jax.tree.map(_add, total, source.read(template, mesh)))
        return jax.block_until_ready(jax.tree.map(_finish, total))

    def load(self, checkpoint: str, config: GrugModelConfig, mesh: jax.sharding.Mesh) -> Transformer:
        """Validate every manifest and expert order, then average one expert matrix at a time."""
        if checkpoint != self.sources[-1].path:
            raise ValueError("Scoring checkpoint must be the last save")
        template = eqx.filter_eval_shape(Transformer.init, config, key=jax.random.PRNGKey(0))
        for source in self.sources:
            source.validate(template)
        shapes, tree = jax.tree.flatten(template)
        groups = defaultdict(list)
        for index, name in enumerate(jax.tree.leaves(leaf_key_paths(template))):
            groups[name if ".expert_mlp." in name else ""].append(index)
        output = [None] * len(shapes)
        for indices in groups.values():
            group = tree.unflatten([s if i in indices else None for i, s in enumerate(shapes)])
            averaged = self._group(group, mesh)
            for index, value in zip(indices, jax.tree.leaves(averaged), strict=True):
                output[index] = value
        for source in self.sources:
            validate_checkpoint_metadata(source.path, source.metadata_digest)
        return tree.unflatten(output)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Resolve absolute steps in one pilot segment and a single 65K inference policy."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--steps", nargs=SAVES, type=int, required=True)
    args = parse_variant_args(argv, parser)
    if args.stage != "ctx65k" or args.size not in (*H100_LADDER_SIZES, "d2048") or not args.checkpoint:
        parser.error("Supply --stage ctx65k and a Mochiko pilot --checkpoint")
    if args.query_adapter or args.context_scales or args.continuous_cache:
        parser.error("Temporal means use native single-pass scoring")
    args.checkpoint = args.checkpoint.rstrip("/")
    parts = args.checkpoint.rsplit("/", 4)
    pilot = PILOT.fullmatch(parts[1]) if len(parts) == 5 else None
    if not pilot or pilot.group(1, 2) != (args.size, "65k") or not parts[2] or parts[3] != "checkpoints":
        parser.error("Checkpoint must be a 65K pilot of the requested size")
    if args.steps != sorted(set(args.steps)) or parts[-1] != f"step-{args.steps[-1]}":
        parser.error("--steps must increase strictly and end at --checkpoint")
    variant = pilot[5]
    if re.search(r"-(qgate|kv\d+to|s\d+)", variant):
        parser.error("Use standard Mochiko parameters and attention layers")
    staged = re.search(r"-p(\d+)(?:-|$)", variant)
    if staged or "direct4k" in variant.split("-"):
        start = _handoff(args.size, "ctx16k") + (int(staged[1]) if staged else 0)
    else:
        start = _handoff(args.size, "ctx65k")
    if not start + int(pilot[6] or 0) < args.steps[0] or args.steps[-1] > start + int(pilot[4]):
        parser.error("Every save must lie within this pilot segment")
    if {"growing", "early"} & set(variant.split("-")):
        if args.qk != LCE_16K.qk_mult or args.log_scale not in (GROWING, EARLY):
            parser.error("Use --qk 1.48 and --log-scale 16384 .2 1 or 5632 .113 1 for the growing or early runs")
    elif args.qk not in (None, LCE_65K.qk_mult) or args.log_scale is not None:
        parser.error("Use standard 65K attention for standard runs")
    return args


def main():
    args = parse_args()
    configure_coreweave_s3()
    root = args.checkpoint.rsplit("/", 1)[0]
    mean = TemporalMean(tuple(Endpoint.open(f"{root}/step-{step}") for step in args.steps))
    score_variant(args, load_weights=mean.load, provenance=mean.metadata(), counts=args.counts)


if __name__ == "__main__":
    main()
