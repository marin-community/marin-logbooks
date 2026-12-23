# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Teacher-forced log probabilities from a native Mochiko checkpoint."""

import dataclasses
import functools
import json
import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.cutlass_kernel_cache import cutlass_kernel_cache, install
from levanter.grug.attention import AttentionMask
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss
from levanter.grug.sharding import compact_grug_mesh
from marin.execution.lazy import StepContext
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import (
    LCE_65K,
    LCE_262K,
    LCE_PHASES,
    LogScaling,
    lce_continuation,
    lce_model,
)
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import (
    H100LadderRung,
    final_checkpoint_path,
    ladder_schedule,
)
from experiments.grug.moe_hero_ep.mochiko import CONTEXT_STAGE_VERSION, STAGES, mochiko_stages
from experiments.grug.moe_hero_ep.model import (
    _BATCH_AXES as BATCH_AXES,
)
from experiments.grug.moe_hero_ep.model import (
    CausalSelfAttention,
    GrugModelConfig,
    QueryGate,
    Transformer,
    _long_layer_schedule,
    _visible_full_causal_keys,
)
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.ops.vibe_check.sample import COMPUTE_POLICY, expected_logprobs
from experiments.grug.moe_hero_ep.small_scale_abl_launch import SMALL_SHAPES
from experiments.grug.moe_hero_ep.train import HANDOFF_METADATA_KEY, _move_tree_to_eval_mesh, expert_collapsed_eval_mesh
from experiments.grug.moe_hero_ep.weights import restore_weights
from experiments.marin_tokenizer import marin_tokenizer

from .kv_expansion import GlobalKVExpansion
from .query_adapter import RAMP_FLOOR, AdaptedModel, QueryParams, adapted_model

MOCHIKO_PREFIX = "s3://marin-us-east-02a/marin"
TOKENIZER_REVISION = "a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2"


def stage_model_and_checkpoint(size: str, stage: str) -> tuple[GrugModelConfig, str]:
    """Resolve the exact seed-zero architecture and final step without loading training data."""
    if stage not in STAGES[:-1]:
        raise ValueError(f"Expected a pre-SFT Mochiko stage, got {stage!r}")
    if size == "d2048":
        # f37fbcfec545fd982579921aefcdee62adb25dc9 trains this rung on 16 four-GPU GB200 nodes.
        schedule = ladder_schedule(H100LadderRung(SMALL_SHAPES[size], gpus_per_task=4, task_count=16))
        model, step = schedule.model, schedule.steps
        if stage != "ctx4k":
            phase = LCE_PHASES[STAGES.index(stage) - 1]
            model = lce_model(model, phase)
            step = lce_continuation(step, phase).stop_step
        root = f"{MOCHIKO_PREFIX}/grug/mochiko-{size}-{stage}/{CONTEXT_STAGE_VERSION}"
        return model, final_checkpoint_path(root, step)
    run = mochiko_stages(size, stop_after=stage)[-1]
    config = run.build_config(StepContext.for_fingerprint(run.runtime_args.keys(), run.deps))
    return config.model, final_checkpoint_path(run.path(MOCHIKO_PREFIX), config.stop_after_steps)


def inference_attention(
    model: GrugModelConfig,
    *,
    qk_mult: float | None = None,
    log_scale: LogScaling | None = None,
    query_gate_scale: float = 0.0,
) -> GrugModelConfig:
    """Keep the stage's attention settings unless an inference override is supplied."""
    if query_gate_scale:
        model = dataclasses.replace(model, query_gate=QueryGate(query_gate_scale))
    if qk_mult is not None:
        model = dataclasses.replace(model, qk_mult=qk_mult)
    if log_scale is None:
        return model
    return dataclasses.replace(
        model,
        log_scaling_n_floor=log_scale.n_floor,
        log_scaling_alpha=log_scale.alpha,
        log_scaling_power=log_scale.power,
    )


def query_gate_metadata(gate: QueryGate) -> dict:
    """Identify the gate on each score, including inference crossovers on the same weights."""
    recipe = dict(query_gate_scale=gate.scale, query_gate_floor=gate.floor, query_gate_cap=gate.cap)
    return dict(**recipe, adapter_sha256=digest(recipe))


class _RampedAttention(eqx.Module):
    """Apply one log multiplier per global layer through Mochiko's existing Q-scale input."""

    attention: CausalSelfAttention
    log_multiplier: jax.Array
    floor: int = eqx.field(static=True)

    def __call__(self, x, mask: AttentionMask, *, disable_rope, is_global, global_query_scale):
        if x.shape[1] > self.floor:
            assert mask.fa4_bounds is not None
            visible = _visible_full_causal_keys(*mask.fa4_bounds)
            # Log-linear from the protected window to four times that many keys.
            progress = jnp.clip(0.5 * jnp.log2(visible.astype(jnp.float32) / self.floor), 0.0, 1.0)
            factor = jnp.exp(self.log_multiplier * progress)
            global_query_scale = factor if global_query_scale is None else global_query_scale * factor
        return self.attention(
            x, mask, disable_rope=disable_rope, is_global=is_global, global_query_scale=global_query_scale
        )


def with_query_ramp(
    model: Transformer, *, depth_ramp: float, uniform_ramp: float, floor: int = RAMP_FLOOR
) -> Transformer:
    """Wrap restored attention under the evaluation mesh, keeping all checkpoint arrays intact.

    At 65K the first and last global layers receive exp(A-D) and exp(A+D)
    respectively. Intermediate global layers are equally spaced in log scale.
    """
    if depth_ramp == uniform_ramp == 0:
        return model
    cfg = model.config
    schedule = np.asarray(_long_layer_schedule(cfg.num_layers, cfg.global_every))
    count = int(schedule.sum())
    depth = np.linspace(-1, 1, count) if count > 1 else np.zeros(1)
    coefficients = np.zeros(cfg.num_layers, dtype=np.float32)
    coefficients[schedule] = uniform_ramp + depth_ramp * depth
    multipliers = jax.sharding.reshard(jnp.asarray(coefficients), P())
    return eqx.tree_at(
        lambda m: m.stacked_blocks.stacked.attn,
        model,
        replace_fn=lambda attention: _RampedAttention(attention, multipliers, floor),
    )


@dataclasses.dataclass(frozen=True)
class QueryTail:
    """Continue the existing global Q multiplier linearly in log visible keys."""

    slope: float
    anchor: float
    knot: int

    @classmethod
    def from_config(cls, cfg: GrugModelConfig, slope: float, *, knot: int = LCE_65K.seq_len) -> "QueryTail":
        anchor = 1.0
        if cfg.log_scaling_n_floor is not None:
            assert cfg.log_scaling_alpha is not None and cfg.log_scaling_power is not None
            growth = math.log(max(knot / cfg.log_scaling_n_floor, 1.0))
            anchor = (1 + cfg.log_scaling_alpha * growth) ** cfg.log_scaling_power
        end = anchor + slope * math.log(LCE_262K.seq_len / knot)
        if not 0 < end <= np.finfo(np.float32).max:
            raise ValueError("Global Q scaling must stay positive and finite through 262,144 visible keys")
        return cls(slope, anchor, knot)

    def metadata(self) -> dict:
        """Identify this parameter-free query adapter in the existing paired analysis."""
        recipe = dict(
            tail_rule="anchor+slope*ln(visible/knot)",
            tail_knot=self.knot,
            tail_anchor=self.anchor,
            tail_slope=self.slope,
        )
        return dict(**recipe, adapter_sha256=digest(recipe))

    def scale(self, visible: jax.Array, original: jax.Array | None) -> jax.Array:
        ratio = jnp.maximum(visible.astype(jnp.float32) / self.knot, 1.0)
        after = self.anchor + self.slope * jnp.log(ratio)
        return jnp.where(visible > self.knot, after, 1.0 if original is None else original)


class _TailAttention(eqx.Module):
    attention: CausalSelfAttention | _RampedAttention
    tail: QueryTail = eqx.field(static=True)

    def __call__(self, x, mask: AttentionMask, *, disable_rope, is_global, global_query_scale):
        if x.shape[1] > self.tail.knot:
            assert mask.fa4_bounds is not None
            visible = _visible_full_causal_keys(*mask.fa4_bounds)
            global_query_scale = self.tail.scale(visible, global_query_scale)
        return self.attention(
            x, mask, disable_rope=disable_rope, is_global=is_global, global_query_scale=global_query_scale
        )


def with_query_tail(model: Transformer, tail: QueryTail) -> Transformer:
    """Apply the tail before any existing per-layer ramp and only on global attention."""
    return eqx.tree_at(
        lambda m: m.stacked_blocks.stacked.attn,
        model,
        replace_fn=lambda attention: _TailAttention(attention, tail),
    )


type WeightLoader = Callable[[str, GrugModelConfig, jax.sharding.Mesh], Transformer]


def _compute_weights(checkpoint: str, model: GrugModelConfig, mesh: jax.sharding.Mesh) -> Transformer:
    metadata = json.loads((StoragePath(checkpoint) / "metadata.json").read_text())
    if HANDOFF_METADATA_KEY in metadata:
        raise ValueError("Checkpoint requires an explicit handoff layout. For expanded KV use --global-kv expanded")
    return _load_compute_weights(checkpoint, model, mesh, metadata_digest=digest(metadata))


def _load_compute_weights(
    checkpoint: str, model: GrugModelConfig, mesh: jax.sharding.Mesh, *, metadata_digest: str
) -> Transformer:
    # Release the FP32 masters leaf by leaf. Holding both complete copies would fill a d1536 worker.
    arrays, structure = jax.tree.flatten(restore_weights(checkpoint, metadata_digest, model, mesh))
    for index, array in enumerate(arrays):
        arrays[index] = jax.block_until_ready(COMPUTE_POLICY.cast_to_compute(array))
    return structure.unflatten(arrays)


def _restore(
    checkpoint: str, model: GrugModelConfig, *, expert_shards: int, load_weights: WeightLoader = _compute_weights
) -> tuple[Transformer, jax.sharding.Mesh]:
    """Load compute weights, then fold the training mesh into the batch mesh for dropless inference."""
    mesh = compact_grug_mesh(expert_axis_size=expert_shards, replica_axis_size=1)
    with jax.set_mesh(mesh):
        weights = load_weights(checkpoint, model, mesh)
    if expert_shards == 1:
        return weights, mesh
    # Each GPU keeps the experts it read. Sonic gathers one layer's experts at a time.
    eval_mesh = expert_collapsed_eval_mesh(mesh)
    with jax.set_mesh(eval_mesh):
        return _move_tree_to_eval_mesh(weights, mesh), eval_mesh


def _restore_global_kv(
    checkpoint: str, model: GrugModelConfig, *, size: str, mode: str, expert_shards: int
) -> tuple[Transformer, jax.sharding.Mesh, dict]:
    """Verify a KV checkpoint, cloning only a tied parent requested for parity."""
    metadata = json.loads((StoragePath(checkpoint) / "metadata.json").read_text())
    expansion = GlobalKVExpansion.for_inference(mode, checkpoint, size, model, metadata)
    fingerprint = digest(metadata)
    weights, mesh = _restore(
        checkpoint,
        dataclasses.replace(model, global_kv_heads=expansion.target_heads),
        expert_shards=expert_shards,
        load_weights=functools.partial(_load_compute_weights, metadata_digest=fingerprint),
    )
    if mode == "clone":
        with jax.set_mesh(mesh):
            weights = expansion.expand_tree(weights)
    recipe = dict(global_kv=mode, kv_handoff=expansion.checkpoint_metadata(), checkpoint_metadata_sha256=fingerprint)
    return weights, mesh, dict(**recipe, adapter_sha256=digest(recipe))


@eqx.filter_jit
def target_states(model: Transformer | AdaptedModel, tokens: jax.Array, positions: jax.Array) -> jax.Array:
    """Read the final hidden state predicting each target."""
    hidden, _ = model(tokens)
    rows = jnp.arange(tokens.shape[0])[:, None]
    return hidden.at[rows, positions].get(out_sharding=P(BATCH_AXES, None, None))


def _project(hidden, head, targets):
    losses = fused_linear_softmax_cross_entropy_loss(hidden, head, targets, reduction="none", implementation="xla")
    return jax.sharding.reshard(-losses, P())


@eqx.filter_jit
def target_logprobs(
    model: Transformer | AdaptedModel, tokens: jax.Array, positions: jax.Array, targets: jax.Array
) -> jax.Array:
    """Project just the requested causal predictor states and stream the vocabulary reduction."""
    return _project(target_states(model, tokens, positions), model.output_proj, targets)


@eqx.filter_jit
def scaled_logprobs(short, full, head, targets, scale):
    """Normalize the model after multiplying the full vs recent logit difference by scale."""
    # The unembedding is linear. Combine states in FP32 and retain the native
    # projection precision so the endpoint scores agree with unmodified runs.
    base = short.astype(jnp.float32)
    adjusted = base + scale * (full.astype(jnp.float32) - base)
    return _project(adjusted.astype(full.dtype), head, targets)


class NativeScorer:
    """Single-host dropless Mochiko inference, using the ladder's H100 evaluation backend."""

    def __init__(
        self,
        size: str,
        stage: str,
        checkpoint: str | None = None,
        *,
        qk_mult: float | None = None,
        log_scale: LogScaling | None = None,
        query_gate_scale: float = 0.0,
        depth_ramp: float = 0.0,
        uniform_ramp: float = 0.0,
        tail_slope: float | None = None,
        global_kv: str | None = None,
        load_weights: WeightLoader = _compute_weights,
    ):
        model, default_checkpoint = stage_model_and_checkpoint(size, stage)
        model = inference_attention(model, qk_mult=qk_mult, log_scale=log_scale, query_gate_scale=query_gate_scale)
        self.gate_metadata = query_gate_metadata(model.query_gate) if model.query_gate is not None else {}
        tail = QueryTail.from_config(model, tail_slope) if tail_slope is not None else None
        self.tail_metadata = tail.metadata() if tail is not None else {}
        self.checkpoint = default_checkpoint if checkpoint is None else checkpoint
        if jax.default_backend() != "gpu":
            raise RuntimeError("Native Mochiko scoring requires the JAX GPU extra")
        configure_coreweave_s3()
        install(cutlass_kernel_cache())
        self.tokenizer = AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION)
        config = dataclasses.replace(
            model,
            moe_implementation="sonic",
            expert_chunks=1,
            shadow_experts=None,
            overflow_rounds=None,
        )
        # d2048's FP32 masters exceed one H100. Read contiguous blocks of the original EP8 shards.
        expert_shards = jax.device_count() if size == "d2048" else 1
        self.kv_metadata = {}
        if global_kv is None:
            weights, self.mesh = _restore(
                self.checkpoint, config, expert_shards=expert_shards, load_weights=load_weights
            )
        else:
            if load_weights is not _compute_weights or tail is not None:
                raise ValueError("global KV scoring requires native weights without tail overrides")
            weights, self.mesh, self.kv_metadata = _restore_global_kv(
                self.checkpoint, config, size=size, mode=global_kv, expert_shards=expert_shards
            )
        with jax.set_mesh(self.mesh):
            self.model = with_query_ramp(weights, depth_ramp=depth_ramp, uniform_ramp=uniform_ramp)
            if tail is not None:
                self.model = with_query_tail(self.model, tail)
        self.query_params: QueryParams | None = None
        self.sharding = NamedSharding(self.mesh, P(BATCH_AXES, None))

    @property
    def scoring_model(self) -> Transformer | AdaptedModel:
        if self.query_params is None:
            return self.model
        return adapted_model(self.model, self.query_params)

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
            return np.asarray(target_logprobs(self.scoring_model, *self._inputs(tokens, positions, targets)))

    def causal_logits(self, tokens: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Project a small set of positions with the entire suffix present for causality checks."""
        width = 1 << (tokens.shape[1] - 1).bit_length()
        padded = np.pad(tokens, ((0, 0), (0, width - tokens.shape[1])))
        with jax.set_mesh(self.mesh):
            ids, indices, _ = self._inputs(padded, positions, np.zeros_like(positions))
            hidden = target_states(self.scoring_model, ids, indices)
            head = jax.sharding.reshard(self.model.output_proj, P())
            return np.asarray(jnp.einsum("bth,hv->btv", hidden, head, preferred_element_type=jnp.float32))

    def score_scales(self, recent, full, scales: tuple[float, ...]) -> np.ndarray:
        """Get [scale, batch, target] log probabilities with two shared forward passes."""
        if not np.array_equal(recent[2], full[2]):
            raise ValueError("The target token IDs must be identical for both histories")
        with jax.set_mesh(self.mesh):
            st, sp, _ = self._inputs(*recent)
            ft, fp, targets = self._inputs(*full)
            a = target_states(self.scoring_model, st, sp)
            b = target_states(self.scoring_model, ft, fp)
            head = self.model.output_proj
            return np.stack(
                [
                    np.asarray(
                        scaled_logprobs(
                            a, b, head, targets, jax.device_put(np.float32(v), NamedSharding(self.mesh, P()))
                        )
                    )
                    for v in scales
                ]
            )

    def score_greedy(
        self, tokens: np.ndarray, positions: np.ndarray, targets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return log probabilities and greedy next-token IDs for short lookup targets."""
        with jax.set_mesh(self.mesh):
            result = expected_logprobs(self.scoring_model, *self._inputs(tokens, positions, targets))
            return np.asarray(result.token_logprobs), np.asarray(result.top_token_ids[..., 0])
