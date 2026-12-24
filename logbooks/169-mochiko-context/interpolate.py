# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score an in-memory interpolation of two Mochiko checkpoints.

Use measure.py's arguments with --stage ctx262k --checkpoint PILOT --fraction 0.5.
The parent defaults to the published 65K checkpoint at d512 through d1536.
For direct pilots or d2048 pass --parent-checkpoint for the exact 65K handoff. Keep --qk
and --log-scale fixed across fractions, including the zero-update control.

For 65K comparisons, --parent-checkpoint gives the fraction-zero model
and --checkpoint gives the fraction-one model. Use the same training
step when comparing variants. For a temporal average, supply an earlier
save of the same run as the parent. Use --scope attention --fraction 1 to transplant
the entire attention branch from the second run into the first.
For AgenticBPB pass --tool-arguments and the pinned session parquet.
For policy_comparison add --history-guard 0 --similarity-scale 16 --token-losses
to record conditional changes alongside native token losses at every panel cap.

Fraction 0 uses parent parameters, 1 uses pilot parameters. With --scope attention
only the attention residual branch moves, including its input norms, gates and
short convolutions in all local and global layers. All other weights stay at
the parent. Each sample needs one ordinary native forward per history.
"""

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum

import equinox as eqx
import jax
import jax.numpy as jnp
from levanter.checkpoint import load_checkpoint_metadata
from levanter.checkpoint_manifest import read_manifest
from levanter.optim.soap import lerp
from levanter.utils.jax_utils import leaf_key_paths
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.checkpointing import load_grug_checkpoint
from experiments.grug.moe_hero_ep.expert_placement import ExpertPlacement
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import H100_LADDER_SIZES
from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer, apply_qb_betas
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.ops.vibe_check.sample import COMPUTE_POLICY
from experiments.grug.moe_hero_ep.weights import (
    PENDING_QB_BETAS_KEY,
    checkpoint_weight_path,
    validate_checkpoint_metadata,
)

from . import agent_score, conditional_bias, measure
from .analysis import NATURAL
from .conditional_report import TEMPERATURE, add_controls
from .direct_262 import PILOTS
from .horizon import PILOT
from .native import TOKENIZER_REVISION, NativeScorer, WeightLoader, stage_model_and_checkpoint
from .policy_comparison import STAGE_CAPS
from .train import D2048_65K_NAME, D2048_65K_STEP, D2048_65K_VERSION, DIRECT_65K

ATTENTION = tuple(f"stacked_blocks.stacked.{name}." for name in ("rms_attn", "attn_gated_norm", "attn", "sconv_attn"))


class Scope(StrEnum):
    ALL = "all"
    ATTENTION = "attention"


@dataclass(frozen=True)
class Endpoint:
    path: str
    metadata_digest: str
    weights: str
    placement: str | None = None

    @classmethod
    def open(cls, path: str) -> "Endpoint":
        """Pin a permanent checkpoint and prefer its FP32 masters over compute copies."""
        metadata = load_checkpoint_metadata(path)
        if metadata.get("is_temporary") is not False or not path.endswith(f"/step-{metadata['step']}"):
            raise ValueError(f"Expected a permanent checkpoint with the requested step at {path}")
        placement = ExpertPlacement.recorded_in(metadata)
        return cls(path, digest(metadata), checkpoint_weight_path(path), placement.fingerprint if placement else None)

    def validate(self, template: Transformer) -> None:
        """Validate all parameters before skipping any tensors for a selective interpolation."""
        manifest = read_manifest(self.path)
        if manifest is None:
            raise ValueError(f"Need the parameter manifest to check the full model at {self.path}")
        prefix = self.weights + "/"
        actual = {a.path.removeprefix(prefix): a.shape for a in manifest.arrays if a.path.startswith(prefix)}
        paths = jax.tree.leaves(leaf_key_paths(template))
        expected = {
            name.replace(".", "/"): spec.shape for name, spec in zip(paths, jax.tree.leaves(template), strict=True)
        }
        if actual != expected:
            bad = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
            raise ValueError(f"Checkpoint parameters differ from model at {self.path}: {bad}")

    def read(self, template: Transformer, mesh: jax.sharding.Mesh) -> Transformer:
        """Restore just the template's populated leaves, applying the pending bias before interpolation."""
        key = self.weights.rsplit("/", 1)[-1]
        # Flat dotted names map to the same Levanter storage paths and avoid
        # treating every omitted leaf as an unsharded array.
        names = jax.tree.leaves(leaf_key_paths(template))
        specs, structure = jax.tree.flatten(template)
        state: dict = {key: dict(zip(names, specs, strict=True))}
        bias = template.stacked_blocks.stacked.mlp.router_bias
        if bias is not None:
            state[PENDING_QB_BETAS_KEY] = jax.ShapeDtypeStruct(bias.shape, jnp.float32)
        loaded = load_grug_checkpoint(state=state, candidate=self.path, mesh=mesh, allow_partial=False)
        model = structure.unflatten([loaded[key][name] for name in names])
        if bias is not None:
            betas = loaded[PENDING_QB_BETAS_KEY]
            if betas.shape != bias.shape:
                raise ValueError(f"Wrong pending router bias shape at {self.path}")
            model = apply_qb_betas(model, betas)
        for value, spec in zip(jax.tree.leaves(model), specs, strict=True):
            if value.shape != spec.shape or not jnp.issubdtype(value.dtype, jnp.floating):
                raise ValueError(f"Incompatible parameter at {self.path}: {value.shape} {value.dtype}")
        return model


@jax.jit
def _blend(parent: jax.Array, child: jax.Array, fraction: float) -> jax.Array:
    mixed = lerp(parent.astype(jnp.float32), child.astype(jnp.float32), jnp.float32(fraction))
    return COMPUTE_POLICY.cast_to_compute(mixed)


@dataclass(frozen=True)
class Interpolation:
    parent: Endpoint
    child: Endpoint
    fraction: float
    scope: Scope

    def __post_init__(self):
        if self.parent.placement != self.child.placement:
            raise ValueError("The checkpoints have different routed expert orders")
        if not 0 <= self.fraction <= 1:
            raise ValueError("The interpolation fraction must be in [0, 1]")

    def metadata(self) -> dict:
        """Keep analysis.read_scores sensitive to mixing fractions, scopes or endpoint pairs."""
        identity = dict(
            parent_checkpoint=self.parent.path,
            child_checkpoint=self.child.path,
            parent_metadata_digest=self.parent.metadata_digest,
            child_metadata_digest=self.child.metadata_digest,
            parent_weights=self.parent.weights,
            child_weights=self.child.weights,
            fraction=self.fraction,
            scope=self.scope.value,
            interpolation_dtype="float32",
            compute_dtype=jnp.dtype(COMPUTE_POLICY.compute_dtype).name,
        )
        return dict(checkpoint=f"interpolation:{digest(identity)}", **identity)

    def _group(self, template: Transformer, mesh: jax.sharding.Mesh, fraction: float) -> Transformer:
        # Synchronize before leaving this scope so both FP32 inputs are releasable
        # before the next expert matrix. Exact endpoints avoid cancellation at 1.
        if fraction in (0, 1):
            endpoint = self.child if fraction == 1 else self.parent
            return jax.block_until_ready(COMPUTE_POLICY.cast_to_compute(endpoint.read(template, mesh)))
        a = self.parent.read(template, mesh)
        b = self.child.read(template, mesh)
        return jax.block_until_ready(jax.tree.map(lambda x, y: _blend(x, y, fraction), a, b))

    def load(self, checkpoint: str, config: GrugModelConfig, mesh: jax.sharding.Mesh) -> Transformer:
        """Build one native compute model using at most one pair of FP32 expert banks at a time."""
        if checkpoint != self.child.path:
            raise ValueError("Scoring checkpoint differs from the interpolation endpoint")
        template = eqx.filter_eval_shape(Transformer.init, config, key=jax.random.PRNGKey(0))
        self.parent.validate(template)
        self.child.validate(template)
        shapes, tree = jax.tree.flatten(template)
        groups = defaultdict(list)
        for index, name in enumerate(jax.tree.leaves(leaf_key_paths(template))):
            bank = name if ".expert_mlp." in name else ""
            fraction = self.fraction if self.scope == Scope.ALL or name.startswith(ATTENTION) else 0.0
            groups[bank, fraction].append(index)
        output = [None] * len(shapes)
        for (_, fraction), indices in groups.items():
            partial = tree.unflatten([s if i in indices else None for i, s in enumerate(shapes)])
            values = self._group(partial, mesh, fraction)
            for index, value in zip(indices, jax.tree.leaves(values), strict=True):
                output[index] = value
        for source in (self.parent, self.child):
            validate_checkpoint_metadata(source.path, source.metadata_digest)
        return tree.unflatten(output)


@dataclass(frozen=True)
class CountPolicy:
    guard: int
    temperature: float


def parse_variant_args(argv: list[str] | None, parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Opt into the fixed count policy by supplying its controls on a native scoring command."""
    add_controls(parser)
    measure.add_length_matched_swap(parser)
    parser.set_defaults(history_guard=None, similarity_scale=None)
    args = measure.parse_args(argv, parser=parser)
    args.counts = None
    if args.history_guard is None and args.similarity_scale is None:
        return args
    if args.length_matched_swap:
        parser.error("The count policy cannot be combined with --length-matched-swap")
    if args.history_guard != 0 or args.similarity_scale != TEMPERATURE or not args.token_losses:
        parser.error("Use --history-guard 0 --similarity-scale 16 --token-losses for policy comparison")
    if args.stage not in STAGE_CAPS or set(args.sources or ()) - set(NATURAL):
        parser.error("Use natural sources at ctx65k or ctx262k for the count policy")
    caps = (*STAGE_CAPS[args.stage], "full")
    if args.conditions and sorted(args.conditions) != sorted(caps):
        parser.error(f"Use --conditions {' '.join(caps)} for the count policy")
    args.conditions = list(caps)
    args.counts = CountPolicy(args.history_guard, args.similarity_scale)
    return args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Resolve paired 65K checkpoints or the 65K parent of a 262K pilot."""
    parser = measure.scoring_parser(__doc__)
    parser.add_argument("--parent-checkpoint")
    parser.add_argument("--tool-arguments", action="store_true")
    parser.add_argument("--fraction", required=True, type=float)
    parser.add_argument("--scope", type=Scope, choices=list(Scope), default=Scope.ALL)
    args = parse_variant_args(argv, parser)
    if args.tool_arguments and (args.stage != "ctx65k" or args.counts is not None):
        parser.error("Use 65K peers without the count policy for the tool-argument comparison")
    if args.stage not in ("ctx65k", "ctx262k") or args.size not in (*H100_LADDER_SIZES, "d2048") or not args.checkpoint:
        parser.error("Supply --stage ctx65k or ctx262k and a corresponding Mochiko pilot --checkpoint")
    if not 0 <= args.fraction <= 1 or args.context_scales or args.continuous_cache or args.query_adapter:
        parser.error("Use --fraction in [0, 1] and ordinary single-pass scoring")
    if args.qk is not None and not (math.isfinite(args.qk) and args.qk > 0):
        parser.error("QK must be positive and finite")
    args.checkpoint = args.checkpoint.rstrip("/")
    parts = args.checkpoint.rsplit("/", 4)
    pilot = PILOT.fullmatch(parts[1]) if len(parts) == 5 else None
    if not pilot or pilot.group(1, 2) != (args.size, args.stage.removeprefix("ctx")) or parts[-2] != "checkpoints":
        parser.error("Pilot size or stage differs from the requested model")
    if args.stage == "ctx65k":
        if not args.parent_checkpoint:
            parser.error("65K comparisons require an explicit --parent-checkpoint")
        args.parent_checkpoint = args.parent_checkpoint.rstrip("/")
        other = args.parent_checkpoint.rsplit("/", 4)
        peer = PILOT.fullmatch(other[1]) if len(other) == 5 else None
        if not peer or peer.group(1, 2) != pilot.group(1, 2):
            parser.error("65K interpolation needs peers of the same size and stage")
        for endpoint in (parts, other):
            if endpoint[-2] != "checkpoints" or not endpoint[-1].startswith("step-") or not endpoint[-1][5:].isdigit():
                parser.error("Expected a permanent step checkpoint for each 65K model")
        if parts[:-1] == other[:-1]:
            if int(other[-1][5:]) >= int(parts[-1][5:]):
                parser.error("A temporal average requires an earlier parent in the same run")
        elif parts[-1] != other[-1]:
            parser.error("Different 65K runs must use the same checkpoint step")
        return args
    if args.size == "d2048" or "direct65" in pilot[5].split("-"):
        if not args.parent_checkpoint or parts[2] != D2048_65K_VERSION:
            parser.error("Use the registered 262K pilot version and an explicit --parent-checkpoint")
        if parts[1] == PILOTS.get(args.size):
            name, start = DIRECT_65K[args.size]
        elif args.size == "d2048" and f"s{D2048_65K_STEP}" in pilot[5].split("-") and "direct65" not in pilot[5]:
            name, start = D2048_65K_NAME, D2048_65K_STEP
        else:
            parser.error("Unrecognized 262K handoff")
        expected = f"{name}/{D2048_65K_VERSION}/checkpoints/step-{start}"
    else:
        _, published = stage_model_and_checkpoint(args.size, "ctx65k")
        expected = "/".join(published.rsplit("/", 5)[1:])
        args.parent_checkpoint = args.parent_checkpoint or published
    args.parent_checkpoint = args.parent_checkpoint.rstrip("/")
    if not args.parent_checkpoint.endswith("/" + expected):
        parser.error("Wrong 65K parent for this pilot")
    step = parts[-1].removeprefix("step-")
    start = int(expected.rsplit("step-", 1)[1])
    if (
        not parts[-1].startswith("step-")
        or not step.isdigit()
        or not int(pilot[6] or 0) < int(step) - start <= int(pilot[4])
    ):
        parser.error("Checkpoint step outside the selected 262K training segment")
    return args


def _scorer(args: argparse.Namespace, load_weights: WeightLoader) -> NativeScorer:
    return NativeScorer(
        args.size,
        args.stage,
        args.checkpoint,
        qk_mult=args.qk,
        log_scale=args.log_scale,
        depth_ramp=args.depth_ramp,
        uniform_ramp=args.uniform_ramp,
        tail_slope=args.tail_slope,
        load_weights=load_weights,
    )


def _score_rows(scorer: NativeScorer, groups, args: argparse.Namespace, counts: CountPolicy | None) -> list[dict]:
    if counts is None:
        return measure.measure(
            scorer, groups, args.batch_tokens, num_devices=scorer.mesh.size, token_losses=args.token_losses
        )
    rows = conditional_bias.score(
        scorer, groups, args.batch_tokens, guard=counts.guard, temperature=counts.temperature, token_losses=True
    )
    for row in rows:
        row["tokenizer_revision"] = TOKENIZER_REVISION
    return rows


def score_variant(
    args: argparse.Namespace, *, load_weights: WeightLoader, provenance: dict, counts: CountPolicy | None = None
) -> None:
    """Score one in-memory weight intervention with its own identity on every native row."""
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    dataset_hash, examples = measure.read_examples(args.corpus, args.per_source, args.sources)
    if counts is not None:
        for ex in examples:
            if ex.source not in NATURAL or set(args.conditions) - ex.prompts.keys():
                raise ValueError(f"Expected every natural panel cap for {ex.source}/{ex.uid}")
    scorer = _scorer(args, load_weights)
    cfg = scorer.model.config
    dataset_hash, groups = measure.scoring_trials(args, scorer.tokenizer, dataset_hash, examples)
    del examples
    if max(width for width, _ in groups) > cfg.max_seq_len:
        raise ValueError(f"Cohort exceeds the {args.stage} window")
    if cfg.log_scaling_n_floor is not None:
        measure.warn_if_short_scaled(groups, cfg.log_scaling_n_floor)
    rows = _score_rows(scorer, groups, args, counts)
    metadata = dict(
        **provenance,
        **scorer.tail_metadata,
        dataset_hash=dataset_hash,
        stage=args.stage,
        size=args.size,
        qk=cfg.qk_mult,
        log_scaling_n_floor=cfg.log_scaling_n_floor,
        log_scaling_alpha=cfg.log_scaling_alpha,
        log_scaling_power=cfg.log_scaling_power,
        depth_ramp=args.depth_ramp,
        uniform_ramp=args.uniform_ramp,
    )
    with fs.open(key, "wt") as output:
        for row in rows:
            output.write(json.dumps({**row, **metadata}, allow_nan=False) + "\n")
    print("wrote", len(rows), args.out, flush=True)


def main():
    args = parse_args()
    configure_coreweave_s3()
    blend = Interpolation(
        Endpoint.open(args.parent_checkpoint), Endpoint.open(args.checkpoint), args.fraction, args.scope
    )
    if args.tool_arguments:
        inputs = agent_score.read_sessions(args)
        scorer = _scorer(args, blend.load)
        agent_score.score_sessions(
            args,
            inputs,
            scorer,
            scorer.model.config,
            scorer.mesh.size,
            dict(**blend.metadata(), **scorer.tail_metadata, adapter_sha256=None),
        )
        return
    score_variant(args, load_weights=blend.load, provenance=blend.metadata(), counts=args.counts)


if __name__ == "__main__":
    main()
