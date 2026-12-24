# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score the uniform FP32 mean of four saves from a 65K or inherited 262K run.

Use measure's --stage ctx65k --size ... --checkpoint LAST and supply --steps
with four increasing absolute checkpoint steps, ending at LAST. Supply the
same --qk and --log-scale as the single-checkpoint evaluation. This probe
uses existing decaying-rate runs, so it differs from Constant-Last4.

For --stage ctx262k use --qk 1.48 --log-scale 16384 .2 1 with a registered
direct65 pilot, the fixed 65K boundary control, the long pool, a tile rotation,
a delayed switch or the staged d2048 trajectory. The long pool and tile rotations use the direct parent
plus 8, 16, 32 and 64 updates. The long periodic-cut runs use any four
consecutive saves of the same standalone run, including the 8/16/32/64 window.
For a delayed switch, supply either the four saves in
the 262K phase or the three matched 65K saves through the handoff followed
by the final 262K save. For example, the latter uses --steps 11697 11718
11759 11791 at d768 with the split checkpoint ending in step-11791.
For the reverse split, supply the final 65K checkpoint and either the four
65K saves or the direct 262K saves at 8, 16, 32 plus the reverse endpoint.
At d768 the aligned reverse window is --steps 11684 11692 11708 11791.
For matched 65K continuations scored at 262K, use one of the exact four-save
windows printed by matched_continuation. Use fractional_split for the
width-scaled controls and their aligned 65K and 262K saves. Add --cut to
fractional_split to select the masked final leg at the same steps. The staged
--steps 224900 224916 224948 225012 resolves the first two saves in the
32-update segment and the last two in the 128-update continuation.
On either d2048 continuation use --steps 224916 224948 225012 225140
at update 256, 224948 225012 225140 225396 at 512, 225012 225140 225396
225908 at 1024 and 225140 225396 225908 226717 at 1833. The final
--checkpoint selects the direct or staged branch, including its earlier saves.
For the final direct 262K window, --tail-slope .16 or .24 changes the
global query scale above 65,536 visible keys. Omit it for native scoring.
Add --history-guard 0 --similarity-scale 16 --token-losses for policy_comparison.
At 262K this requires a panel with 4K, 16K, 32K, 64K, 128K and full views.
"""

import argparse
import re
from collections import defaultdict
from collections.abc import Callable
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

from .chunk_boundary import (
    ADAPTIVE_PILOTS,
    CUT_PERIODIC_PILOTS,
    CUT_PILOTS,
    HALF_CUT_PILOTS,
    LONG_CUT_PILOTS,
    PERIODIC_PILOTS,
    TERMINAL_CUT_PILOTS,
    TERMINAL_CUT_SAVES,
    long_cut_saves,
)
from .cue_training import CUE_PILOTS
from .direct_262 import DIRECT_END, LONG_TARGETS, PILOTS, STAGED_END
from .direct_262 import SAVES as DIRECT_SAVES
from .displacement import MOVE_PILOTS
from .history_view import HISTORY_PILOTS
from .horizon import PILOT, _handoff
from .interpolate import Endpoint, Scope, parse_variant_args, score_variant
from .matched_continuation import MATCHED_PILOTS, handoff_step, offsets
from .matched_exposure import CONTINUATION, DEFAULT
from .measure import scoring_parser
from .native import COMPUTE_POLICY
from .progress_recipes import PILOTS as PROGRESS_PILOTS
from .progress_recipes import WINDOWS as PROGRESS_WINDOWS
from .repeat_pilots import INTERLEAVE_REPEATS, REPEAT_PILOTS
from .split_plan import (
    FRACTIONAL_CUT,
    FRACTIONAL_MATCHED,
    FRACTIONAL_SPLIT,
    REVERSE_HANDOFF,
    REVERSE_PILOTS,
    SPLIT_PILOTS,
    fractional_steps,
    reverse_steps,
)
from .train import D2048_65K_STEP, D2048_65K_VERSION, DELTA_PILOTS, DIRECT_65K, PILOT_WINDOW, REPLAY_PILOTS, TILE_PILOTS

SAVES = 4
TAIL_SLOPES = (0.16, 0.24)
GROWING = LogScaling(LCE_16K.seq_len, 0.20, 1.0)
EARLY = LogScaling(5632, 0.113, 1.0)
STAGED = (DEFAULT, CONTINUATION, STAGED_END)
# Each control is an ordinary run timed to the indicated cut schedule.
SHORTER_CONTROLS = {
    ("d768", "half4"): ("cg169-d768-262k-x16-85-direct65-inherit-b080e933", (13, 26, 53, 85)),
    ("d1024", "cut7"): ("cg169-d1024-262k-x16-230-direct65-inherit-606eb949", (29, 58, 116, 230)),
}
_SHORTER_WINDOWS = {run: window for run, window in SHORTER_CONTROLS.values()}
DENSITY_PILOTS = {
    ("d1024", "return"): "cg169-d1024-262k-x16-64-direct65-inherit-density-return-5f46bf26",
    ("d1024", "placebo"): "cg169-d1024-262k-x16-64-direct65-inherit-density-placebo-4b8d1cd8",
    ("d1536", "return"): "cg169-d1536-262k-x16-64-direct65-inherit-density-return-e863a0c6",
    ("d1536", "placebo"): "cg169-d1536-262k-x16-64-direct65-inherit-density-placebo-0139fead",
    ("d2048", "return"): "cg169-d2048-262k-x16-64-direct65-inherit-density-return-gb200-0389be2d",
    ("d2048", "placebo"): "cg169-d2048-262k-x16-64-direct65-inherit-density-placebo-gb200-ecfbbc16",
}
RATE_PILOTS = {
    ("d1024", "half"): "cg169-d1024-262k-x16-64-direct65-inherit-lr0p5-ad5ba633",
    ("d1024", "focus"): "cg169-d1024-262k-x16-64-direct65-inherit-lr0p5-gattn2-c5c0bdba",
    ("d1536", "half"): "cg169-d1536-262k-x16-64-direct65-inherit-lr0p5-fd0acccd",
    ("d1536", "focus"): "cg169-d1536-262k-x16-64-direct65-inherit-lr0p5-gattn2-60957ee1",
    ("d2048", "half"): "cg169-d2048-262k-x16-64-direct65-inherit-lr0p5-gb200-c7b45b78",
    ("d2048", "focus"): "cg169-d2048-262k-x16-64-direct65-inherit-lr0p5-gattn2-gb200-d18e8062",
}
# Only the global attention Q/K/V/O rates change. Other rates stay at 1x.
GLOBAL_PILOTS = {
    ("d1024", "scaled"): "cg169-d1024-262k-x16-64-direct65-inherit-gattn1p235-6ff08180",
    ("d1024", "fixed"): "cg169-d1024-262k-x16-64-direct65-inherit-gattn1p5-41f84142",
    ("d1536", "scaled"): "cg169-d1536-262k-x16-64-direct65-inherit-gattn1p601-3bb58342",
    ("d1536", "fixed"): "cg169-d1536-262k-x16-64-direct65-inherit-gattn1p5-9bce79f1",
    ("d2048", "scaled"): "cg169-d2048-262k-x16-64-direct65-inherit-gattn1p962-gb200-64c1fa74",
    ("d2048", "fixed"): "cg169-d2048-262k-x16-64-direct65-inherit-gattn1p5-gb200-a73f9768",
}
TEACHER_PILOTS = {
    ("d1024", "aligned"): "cg169-d1024-262k-x16-64-direct65-inherit-teacher-aligned-7c47b1d8",
    ("d1024", "randomized"): "cg169-d1024-262k-x16-64-direct65-inherit-teacher-randomized-93efd2b7",
    ("d1536", "aligned"): "cg169-d1536-262k-x16-64-direct65-inherit-teacher-aligned-91ff6c82",
    ("d1536", "randomized"): "cg169-d1536-262k-x16-64-direct65-inherit-teacher-randomized-a7aeb21d",
    ("d2048", "aligned"): "cg169-d2048-262k-x16-64-direct65-inherit-teacher-aligned-gb200-d3d41faf",
    ("d2048", "randomized"): "cg169-d2048-262k-x16-64-direct65-inherit-teacher-randomized-gb200-406a1e1a",
}
EVIDENCE_PILOTS = {
    ("d1024", "current"): "cg169-d1024-262k-x16-64-direct65-inherit-evidence-current-a9858846",
    ("d1024", "delayed"): "cg169-d1024-262k-x16-64-direct65-inherit-evidence-delayed-98b0d173",
    ("d1536", "current"): "cg169-d1536-262k-x16-64-direct65-inherit-evidence-current-949ef9d7",
    ("d1536", "delayed"): "cg169-d1536-262k-x16-64-direct65-inherit-evidence-delayed-08983bcb",
    ("d2048", "current"): "cg169-d2048-262k-x16-64-direct65-inherit-evidence-current-gb200-93eedfab",
    ("d2048", "delayed"): "cg169-d2048-262k-x16-64-direct65-inherit-evidence-delayed-gb200-b4fd7bbf",
}
POOL_PILOTS = {
    "d768": "cg169-d768-262k-x16-64-direct65-inherit-pool262144-5658b885",
    "d1024": "cg169-d1024-262k-x16-64-direct65-inherit-pool262144-13143d37",
    "d1536": "cg169-d1536-262k-x16-64-direct65-inherit-pool262144-cfb37f0f",
    "d2048": "cg169-d2048-262k-x16-64-direct65-inherit-pool262144-gb200-587a473c",
}


def aligned_split_steps(size: str, target: int) -> tuple[int, ...]:
    """Return absolute saves near 1/8, 1/4, 1/2 and all of the split training budget."""
    if (size, target) not in SPLIT_PILOTS:
        raise ValueError("Expected a registered delayed switch")
    matched = tuple(handoff_step(size, target // divisor) for divisor in (8, 4, 2))
    return (*matched, matched[-1] + target // 2)


def aligned_reverse_steps(size: str) -> tuple[int, ...]:
    """Return the three direct 262K saves through handoff and the final reverse 65K save."""
    start = DIRECT_65K[size][1]
    direct = tuple(start + REVERSE_HANDOFF // divisor for divisor in (4, 2, 1))
    return (*direct, reverse_steps(size)[-1])


def _source_paths(last: str, steps: list[int]) -> tuple[str, ...]:
    parts = last.rsplit("/", 4)
    pilot = PILOT.fullmatch(parts[1]) if len(parts) == 5 else None
    # The d1536 reference already has both aligned and single-phase means.
    if pilot and (
        parts[1] == FRACTIONAL_CUT.get(pilot[1])
        or (pilot[1] != "d1536" and parts[1] in (FRACTIONAL_MATCHED.get(pilot[1]), FRACTIONAL_SPLIT.get(pilot[1])))
    ):
        root, run, version, _, _ = parts
        size = pilot[1]
        expected = fractional_steps(size, split=run != FRACTIONAL_MATCHED[size])
        if (
            version != D2048_65K_VERSION
            or tuple(steps) != expected
            or last != f"{root}/{run}/{version}/checkpoints/step-{expected[-1]}"
        ):
            raise ValueError("Expected the registered width-scaled four-save window")
        directory = f"{root}/{FRACTIONAL_MATCHED[size]}/{version}/checkpoints"
        return (*(f"{directory}/step-{step}" for step in steps[:-1]), last)
    if pilot and parts[1] == REVERSE_PILOTS.get(pilot[1]):
        root, run, version, _, _ = parts
        size = pilot[1]
        if version != D2048_65K_VERSION or last != f"{root}/{run}/{version}/checkpoints/step-{reverse_steps(size)[-1]}":
            raise ValueError("Expected the registered reverse split endpoint")
        if tuple(steps) == aligned_reverse_steps(size):
            directory = f"{root}/{PILOTS[size]}/{version}/checkpoints"
            return (*(f"{directory}/step-{step}" for step in steps[:-1]), last)
        if tuple(steps) != reverse_steps(size):
            raise ValueError("Expected the aligned or second-phase saves for the reverse split")
    if pilot and parts[1] == MATCHED_PILOTS.get(pilot[1]):
        saves = [DIRECT_65K[pilot[1]][1] + step for step in offsets(pilot[1])]
        windows = [saves[i : i + SAVES] for i in range(len(saves) - SAVES + 1)]
        if parts[2] != D2048_65K_VERSION or steps not in windows:
            raise ValueError("Expected a registered four-save window for this matched 65K continuation")
    if not pilot or pilot[2] != "262k":
        directory = last.rsplit("/", 1)[0]
        return tuple(f"{directory}/step-{step}" for step in steps)

    root, run, version, _, _ = parts
    if version != D2048_65K_VERSION:
        raise ValueError(f"Expected 262K version {D2048_65K_VERSION}")
    paths = []
    # Both d2048 trajectories start at 224884. The exact final artifact
    # selects the branch, and a boundary save belongs to its earlier segment.
    if run in STAGED or run == DIRECT_END:
        if run in STAGED:
            origin, segments = D2048_65K_STEP, STAGED
        else:
            origin, segments = DIRECT_65K["d2048"][1], (PILOTS["d2048"], DIRECT_END)
        # Both branches have the same permanent offsets but different physical owners.
        if any(step - origin not in (*DIRECT_SAVES["d2048"], *LONG_TARGETS) for step in steps):
            raise ValueError("Expected permanent saves from the d2048 continuation")
    elif run in (PILOTS.get(pilot[1]), CUT_PILOTS.get(pilot[1])):
        origin, segments = DIRECT_65K[pilot[1]][1], (run,)
    elif run in _SHORTER_WINDOWS:
        origin, segments = DIRECT_65K[pilot[1]][1], (run,)
        if tuple(step - origin for step in steps) != _SHORTER_WINDOWS[run]:
            raise ValueError("Expected the registered final window of this shorter ordinary control")
    elif run in PROGRESS_PILOTS.values():
        origin, segments = DIRECT_65K[pilot[1]][1], (run,)
        if steps != [origin + t for t in PROGRESS_WINDOWS[pilot[1]]]:
            raise ValueError("Expected the registered four saves at seven percent of the direct 262K budget")
    elif (
        run in (LONG_CUT_PILOTS.get(pilot[1]), HALF_CUT_PILOTS.get(pilot[1]))
        or run in ADAPTIVE_PILOTS.values()
        or run in INTERLEAVE_REPEATS.values()
        or run in TERMINAL_CUT_PILOTS.values()
    ):
        origin, segments = DIRECT_65K[pilot[1]][1], (run,)
        saves = TERMINAL_CUT_SAVES if run in TERMINAL_CUT_PILOTS.values() else long_cut_saves(pilot[1])
        window = tuple(step - origin for step in steps)
        if not any(saves[i : i + SAVES] == window for i in range(len(saves) - SAVES + 1)):
            raise ValueError("Expected consecutive permanent saves from the standalone run")
    elif (
        run == POOL_PILOTS.get(pilot[1])
        or run in RATE_PILOTS.values()
        or run in GLOBAL_PILOTS.values()
        or run in EVIDENCE_PILOTS.values()
        or run in TEACHER_PILOTS.values()
        or run in HISTORY_PILOTS.values()
        or run in CUE_PILOTS.values()
        or run in DELTA_PILOTS.values()
        or run in DENSITY_PILOTS.values()
        or run in MOVE_PILOTS.values()
        or run in TILE_PILOTS.values()
        or run in REPLAY_PILOTS.values()
        or run in PERIODIC_PILOTS.values()
        or run in CUT_PERIODIC_PILOTS.values()
        or run in REPEAT_PILOTS.values()
    ):
        origin, segments = DIRECT_65K[pilot[1]][1], (run,)
        if steps != [origin + t for t in PILOT_WINDOW]:
            raise ValueError("Expected the four registered 8, 16, 32 and 64 saves")
    elif run == SPLIT_PILOTS.get((pilot[1], int(pilot[4]) * 2)):
        duration = int(pilot[4])
        origin, segments = handoff_step(pilot[1], duration), (run,)
        if tuple(steps) == aligned_split_steps(pilot[1], duration * 2):
            # The handoff save belongs to the 65K run. Only the endpoint is after origin.
            directory = f"{root}/{MATCHED_PILOTS[pilot[1]]}/{version}/checkpoints"
            paths.extend(f"{directory}/step-{step}" for step in steps[:-1])
        elif steps != [origin + duration // divisor for divisor in (8, 4, 2, 1)]:
            raise ValueError("Expected the aligned or second-phase saves for the delayed switch")
    else:
        raise ValueError("Expected a registered inherited 262K pilot")
    for name in segments:
        segment = PILOT.fullmatch(name)
        assert segment is not None
        lower, upper = int(segment[6] or 0), int(segment[4])
        paths.extend(
            f"{root}/{name}/{version}/checkpoints/step-{step}" for step in steps if lower < step - origin <= upper
        )
    if len(paths) != SAVES or paths[-1] != last:
        raise ValueError("Steps outside the selected 262K trajectory or wrong final segment")
    return tuple(paths)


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
        if len(self.sources) != SAVES:
            raise ValueError("Expected four saves of one run")
        if any(not re.search(r"/checkpoints/step-[1-9]\d*$", source.path) for source in self.sources):
            raise ValueError("Expected permanent step paths")
        if self.steps != sorted(set(self.steps)):
            raise ValueError("Checkpoint steps must increase strictly")
        if tuple(s.path for s in self.sources) != _source_paths(self.sources[-1].path, self.steps):
            raise ValueError("Expected four saves of one run in their original segments")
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

    def sum_group(self, template: Transformer, mesh: jax.sharding.Mesh, *, require_fp32: bool = False) -> Transformer:
        """Sum the four corrected saves in FP32 before any compute-precision cast."""

        def read(source: Endpoint) -> Transformer:
            group = source.read(template, mesh)
            if require_fp32 and any(x.dtype != jnp.float32 for x in jax.tree.leaves(group)):
                raise ValueError(f"Expected authoritative FP32 weights at {source.path}")
            return group

        total = jax.tree.map(lambda x: x.astype(jnp.float32), read(self.sources[0]))
        # Donating the accumulator and waiting after each addition limits live
        # FP32 buffers to the running sum and the current donor.
        for source in self.sources[1:]:
            total = jax.block_until_ready(jax.tree.map(_add, total, read(source)))
        return total

    def _group(self, template: Transformer, mesh: jax.sharding.Mesh) -> Transformer:
        return jax.block_until_ready(jax.tree.map(_finish, self.sum_group(template, mesh)))

    def load(self, checkpoint: str, config: GrugModelConfig, mesh: jax.sharding.Mesh) -> Transformer:
        """Validate every manifest and expert order, then average one expert matrix at a time."""
        return stream_groups(checkpoint, config, mesh, self.sources, self._group)


def stream_groups(
    checkpoint: str,
    config: GrugModelConfig,
    mesh: jax.sharding.Mesh,
    sources: tuple[Endpoint, ...],
    combine: Callable[[Transformer, jax.sharding.Mesh], Transformer],
) -> Transformer:
    """Validate all endpoint manifests, combine one group at a time and recheck metadata."""
    if checkpoint != sources[-1].path:
        raise ValueError("Scoring checkpoint must be the last save")
    template = eqx.filter_eval_shape(Transformer.init, config, key=jax.random.PRNGKey(0))
    for source in sources:
        source.validate(template)
    shapes, tree = jax.tree.flatten(template)
    groups = defaultdict(list)
    for index, name in enumerate(jax.tree.leaves(leaf_key_paths(template))):
        groups[name if ".expert_mlp." in name else ""].append(index)
    output = [None] * len(shapes)
    for indices in groups.values():
        group = tree.unflatten([s if i in indices else None for i, s in enumerate(shapes)])
        averaged = combine(group, mesh)
        for index, value in zip(indices, jax.tree.leaves(averaged), strict=True):
            output[index] = value
    for source in sources:
        validate_checkpoint_metadata(source.path, source.metadata_digest)
    return tree.unflatten(output)


def parse_args(argv: list[str] | None = None, *, parser: argparse.ArgumentParser | None = None) -> argparse.Namespace:
    """Resolve absolute steps and inference settings for a single training trajectory."""
    if parser is None:
        parser = scoring_parser(__doc__)
        parser.allow_abbrev = False
    parser.add_argument("--steps", nargs=SAVES, type=int, required=True)
    args = parse_variant_args(argv, parser)
    if args.stage not in ("ctx65k", "ctx262k") or args.size not in (*H100_LADDER_SIZES, "d2048") or not args.checkpoint:
        parser.error("Supply --stage ctx65k or ctx262k and a Mochiko pilot --checkpoint")
    if args.query_adapter or args.context_scales or args.continuous_cache:
        parser.error("Temporal means use native single-pass scoring")
    args.checkpoint = args.checkpoint.rstrip("/")
    parts = args.checkpoint.rsplit("/", 4)
    pilot = PILOT.fullmatch(parts[1]) if len(parts) == 5 else None
    phase = args.stage.removeprefix("ctx")
    if not pilot or pilot[1] != args.size or not parts[2] or parts[3] != "checkpoints":
        parser.error("Checkpoint must match the requested pilot size and stage")
    reverse = parts[1] == REVERSE_PILOTS.get(args.size)
    if reverse and phase != "262k":
        parser.error("Score the reverse split with --stage ctx262k")
    matched = parts[1] in (MATCHED_PILOTS.get(args.size), FRACTIONAL_MATCHED.get(args.size))
    if pilot[2] != phase and not (phase == "262k" and (reverse or matched)):
        parser.error("Only registered matched or reverse 65K runs may cross stages")
    if args.steps != sorted(set(args.steps)) or parts[-1] != f"step-{args.steps[-1]}":
        parser.error("--steps must increase strictly and end at --checkpoint")
    try:
        args.source_paths = _source_paths(args.checkpoint, args.steps)
    except ValueError as exc:
        parser.error(str(exc))
    if args.tail_slope is not None:
        if args.stage != "ctx262k" or args.size not in PILOTS or args.counts or args.length_matched_swap:
            parser.error("Use --tail-slope only with ordinary 262K direct means")
        run = DIRECT_END if args.size == "d2048" else PILOTS[args.size]
        window = LONG_TARGETS if args.size == "d2048" else DIRECT_SAVES[args.size][-SAVES:]
        steps = [DIRECT_65K[args.size][1] + t for t in window]
        if parts[1] != run or args.steps != steps or args.tail_slope not in TAIL_SLOPES:
            parser.error("Use --tail-slope .16 or .24 on the final direct four-save window")
    if args.stage == "ctx262k":
        if args.qk != LCE_16K.qk_mult or args.log_scale != GROWING or args.depth_ramp or args.uniform_ramp:
            parser.error("Inherited 262K pilots require --qk 1.48 --log-scale 16384 .2 1 without additional ramps")
        return args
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
    mean = TemporalMean(tuple(Endpoint.open(path) for path in args.source_paths))
    score_variant(args, load_weights=mean.load, provenance=mean.metadata(), counts=args.counts)


if __name__ == "__main__":
    main()
