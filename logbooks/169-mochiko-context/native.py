# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Teacher-forced log probabilities from a native Mochiko checkpoint."""

import dataclasses
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.cutlass_kernel_cache import cutlass_kernel_cache, install
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss
from levanter.grug.sharding import compact_grug_mesh
from marin.execution.lazy import StepContext
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import final_checkpoint_path
from experiments.grug.moe_hero_ep.mochiko import STAGES, mochiko_stages
from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.ops.vibe_check.sample import COMPUTE_POLICY, expected_logprobs
from experiments.grug.moe_hero_ep.weights import restore_weights
from experiments.marin_tokenizer import marin_tokenizer

MOCHIKO_PREFIX = "s3://marin-us-east-02a/marin"
TOKENIZER_REVISION = "a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2"
BATCH_AXES = ("replica_dcn", "data", "expert")


def stage_model_and_checkpoint(size: str, stage: str) -> tuple[GrugModelConfig, str]:
    """Resolve the exact seed-zero architecture and final step without loading training data."""
    if stage not in STAGES[:-1]:
        raise ValueError(f"Expected a pre-SFT Mochiko stage, got {stage!r}")
    run = mochiko_stages(size, stop_after=stage)[-1]
    config = run.build_config(StepContext.for_fingerprint(run.runtime_args.keys(), run.deps))
    return config.model, final_checkpoint_path(run.path(MOCHIKO_PREFIX), config.stop_after_steps)


def _restore(checkpoint: str, model: GrugModelConfig, mesh: jax.sharding.Mesh) -> Transformer:
    metadata = json.loads((StoragePath(checkpoint) / "metadata.json").read_text())
    # Release the FP32 masters leaf by leaf. Holding both complete copies would fill a d1536 worker.
    arrays, structure = jax.tree.flatten(restore_weights(checkpoint, digest(metadata), model, mesh))
    for index, array in enumerate(arrays):
        arrays[index] = jax.block_until_ready(COMPUTE_POLICY.cast_to_compute(array))
    return structure.unflatten(arrays)


@eqx.filter_jit
def target_logprobs(model: Transformer, tokens: jax.Array, positions: jax.Array, targets: jax.Array) -> jax.Array:
    """Project just the requested causal predictor states and stream the vocabulary reduction."""
    hidden, _ = model(tokens)
    rows = jnp.arange(tokens.shape[0])[:, None]
    selected = hidden.at[rows, positions].get(out_sharding=P(BATCH_AXES, None, None))
    losses = fused_linear_softmax_cross_entropy_loss(
        selected, model.output_proj, targets, reduction="none", implementation="xla"
    )
    return jax.sharding.reshard(-losses, P())


class NativeScorer:
    """Single-host dropless Mochiko inference, using the ladder's H100 evaluation backend."""

    def __init__(self, size: str, stage: str, checkpoint: str | None = None, *, qk_mult: float | None = None):
        model, default_checkpoint = stage_model_and_checkpoint(size, stage)
        self.checkpoint = default_checkpoint if checkpoint is None else checkpoint
        if jax.default_backend() != "gpu":
            raise RuntimeError("Native Mochiko scoring requires the JAX GPU extra")
        configure_coreweave_s3()
        install(cutlass_kernel_cache())
        self.tokenizer = AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION)
        self.mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
        self.sharding = NamedSharding(self.mesh, P(BATCH_AXES, None))
        config = dataclasses.replace(
            model,
            qk_mult=model.qk_mult if qk_mult is None else qk_mult,
            moe_implementation="sonic",
            expert_chunks=1,
            shadow_experts=None,
            overflow_rounds=None,
        )
        with jax.set_mesh(self.mesh):
            self.model = _restore(self.checkpoint, config, self.mesh)

    def _inputs(self, tokens: np.ndarray, positions: np.ndarray, targets: np.ndarray) -> list[jax.Array]:
        if tokens.ndim != 2 or positions.ndim != 2 or positions.shape != targets.shape or len(positions) != len(tokens):
            raise ValueError("Expected tokens [B, S], positions and targets [B, T]")
        if len(tokens) % self.mesh.size:
            raise ValueError(f"Batch size must be divisible by {self.mesh.size}")
        if positions.min() < 0 or positions.max() >= tokens.shape[1]:
            raise ValueError("Prediction position outside the input sequence")
        if targets.min() < 0 or targets.max() >= self.model.config.vocab_size:
            raise ValueError("Target outside the vocabulary")
        return [jax.device_put(x, self.sharding) for x in (tokens, positions, targets)]

    def score(self, tokens: np.ndarray, positions: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Return natural log probabilities for each supplied logit index and target ID.

        Pad batch rows to a multiple of the GPU count. Both [batch, targets] arrays
        use valid indices, including padding. The caller masks the padded outputs.
        """
        with jax.set_mesh(self.mesh):
            return np.asarray(target_logprobs(self.model, *self._inputs(tokens, positions, targets)))

    def score_greedy(
        self, tokens: np.ndarray, positions: np.ndarray, targets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return log probabilities and greedy next-token IDs for short lookup targets."""
        with jax.set_mesh(self.mesh):
            result = expected_logprobs(self.model, *self._inputs(tokens, positions, targets))
            return np.asarray(result.token_logprobs), np.asarray(result.top_token_ids[..., 0])
