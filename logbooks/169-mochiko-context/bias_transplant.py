# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a native Mochiko recipient with another checkpoint's effective expert routing biases.

Use --checkpoint RECIPIENT --donor-checkpoint DONOR with measure.py's usual
size, stage, corpus, attention and output arguments. To separate the effect of
the final bias from the training path, score both swap directions at a matched
update and compare them with both unmodified models. A self-swap checks parity.
"""

import argparse
import math
import re
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.checkpointing import load_grug_checkpoint
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import H100_LADDER_SIZES
from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer, apply_qb_betas
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.weights import PENDING_QB_BETAS_KEY, validate_checkpoint_metadata

from . import measure
from .horizon import PILOT
from .interpolate import Endpoint, score_variant
from .native import COMPUTE_POLICY, _compute_weights


@dataclass(frozen=True)
class BiasTransplant:
    """Read the recipient normally and only the pending quantiles from the donor."""

    recipient: Endpoint
    donor: Endpoint

    def __post_init__(self):
        if self.recipient.placement != self.donor.placement:
            raise ValueError("The checkpoints have different routed expert orders")

    def metadata(self) -> dict:
        """Assign a directional hybrid identity for analysis.read_scores."""
        identity = dict(
            recipient_checkpoint=self.recipient.path,
            recipient_metadata_digest=self.recipient.metadata_digest,
            recipient_weights=self.recipient.weights,
            donor_checkpoint=self.donor.path,
            donor_metadata_digest=self.donor.metadata_digest,
            donor_field=PENDING_QB_BETAS_KEY,
            expert_placement=self.recipient.placement,
            compute_dtype=jnp.dtype(COMPUTE_POLICY.compute_dtype).name,
        )
        return dict(checkpoint=f"router_bias:{digest(identity)}", **identity)

    def load(self, checkpoint: str, config: GrugModelConfig, mesh: jax.sharding.Mesh) -> Transformer:
        """Substitute the inference-time bias in FP32 and cast that single leaf to the native dtype."""
        if checkpoint != self.recipient.path:
            raise ValueError("Scoring checkpoint differs from the transplant recipient")
        template = eqx.filter_eval_shape(Transformer.init, config, key=jax.random.PRNGKey(0))
        self.recipient.validate(template)
        self.donor.validate(template)
        shape = (config.num_layers, config.num_experts)
        state = load_grug_checkpoint(
            state={PENDING_QB_BETAS_KEY: jax.ShapeDtypeStruct(shape, jnp.float32)},
            candidate=self.donor.path,
            mesh=mesh,
            allow_partial=False,
        )
        pending = state[PENDING_QB_BETAS_KEY]
        if pending.shape != shape or not bool(jnp.all(jnp.isfinite(pending))):
            raise ValueError("Invalid donor quantile-balancing tensor")
        # The raw router_bias in a saved model can be one update behind.
        # Native inference replaces it with the centered negative pending betas.
        recipient = _compute_weights(checkpoint, config, mesh)
        hybrid = apply_qb_betas(recipient, pending)
        for endpoint in (self.recipient, self.donor):
            validate_checkpoint_metadata(endpoint.path, endpoint.metadata_digest)
        return eqx.tree_at(
            lambda model: model.stacked_blocks.stacked.mlp.router_bias,
            hybrid,
            replace_fn=COMPUTE_POLICY.cast_to_compute,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Require known Mochiko artifact families with the same width and extension stage."""
    parser = measure.scoring_parser(__doc__)
    parser.add_argument("--donor-checkpoint", required=True)
    args = measure.parse_args(argv, parser=parser)
    if not args.checkpoint or args.size not in (*H100_LADDER_SIZES, "d2048"):
        parser.error("Supply --checkpoint for a native Mochiko recipient")
    if args.query_adapter or args.context_scales or args.continuous_cache:
        parser.error("Use ordinary single-pass scoring for the routing transplant")
    if args.qk is not None and not (math.isfinite(args.qk) and args.qk > 0):
        parser.error("QK must be positive and finite")
    args.checkpoint = args.checkpoint.rstrip("/")
    args.donor_checkpoint = args.donor_checkpoint.rstrip("/")
    for path in (args.checkpoint, args.donor_checkpoint):
        parts = path.rsplit("/", 4)
        if len(parts) != 5 or not parts[2] or parts[-2] != "checkpoints" or not re.fullmatch(r"step-\d+", parts[-1]):
            parser.error("Expected explicit Mochiko checkpoints ending in checkpoints/step-N")
        pilot = PILOT.fullmatch(parts[1])
        if parts[1] != f"mochiko-{args.size}-{args.stage}" and (
            not pilot or pilot.group(1, 2) != (args.size, args.stage.removeprefix("ctx"))
        ):
            parser.error(f"Checkpoint size or stage differs from the requested model at {path}")
    return args


def main():
    args = parse_args()
    configure_coreweave_s3()
    trial = BiasTransplant(Endpoint.open(args.checkpoint), Endpoint.open(args.donor_checkpoint))
    score_variant(args, load_weights=trial.load, provenance=trial.metadata())


if __name__ == "__main__":
    main()
