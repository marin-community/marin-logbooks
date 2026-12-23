# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit the final block's shared MLP output matrices once per document and view.

Each view supplies four separately masked spans of 512 prompt tokens. Fit the
last 256 next-token labels in each. Spread samples include the first and last
spans. Recent samples tile the last 2048 tokens. Each row starts at the same
checkpoint, with no momentum or state shared across rows. For the concatenated
down matrices W and gradient g of that row's mean CE, use -rate * ||W|| * g/||g||.

Run with the native measure flags plus --sampling spread|recent --rate .004.
Rate zero exercises the entire fit and scoring path. The ordinary conditional
score format contains the adapted model's direct and corrected token losses.
Use policy_comparison --panel CORPUS FROZEN ADAPTED --coefficient .125 to compare
both policies. Both files need all four views and the same frozen checkpoint.
"""

import argparse
import copy
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import batched
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss
from rigging.filesystem.buckets import filesystem_for

from experiments.grug.moe_hero_ep.model import DenseMLP, Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

from .analysis import NATURAL
from .conditional_bias import _conditional_record, predict
from .conditional_report import TEMPERATURE
from .measure import grouped_trials, load_scorer, pack, parse_args, read_examples
from .native import BATCH_AXES, TOKENIZER_REVISION, NativeScorer
from .query_adapter import CE_BLOCK, _frozen_prefix
from .residual_report import CAPS

SPANS = 4
RATES = (0.0, 0.001, 0.004, 0.016)


@dataclass(frozen=True)
class PromptStep:
    """The same prompt-only sampling rule and relative step size apply at every cap."""

    sampling: Literal["spread", "recent"]
    rate: float
    span: int = 512

    def __post_init__(self):
        if self.sampling not in ("spread", "recent") or self.rate not in RATES or self.span < 2 or self.span % 2:
            raise ValueError("Expected spread or recent sampling, a pilot rate and an even span length")

    def sample(self, prompt: Sequence[int]) -> np.ndarray:
        """Extract independent, nonoverlapping spans directly from the prompt IDs."""
        width = SPANS * self.span
        if len(prompt) < width:
            raise ValueError(f"Need {width} prompt tokens for the matched fit, received {len(prompt)}")
        if self.sampling == "recent":
            return np.asarray(prompt[-width:], dtype=np.int32)
        starts = [i * (len(prompt) - self.span) // (SPANS - 1) for i in range(SPANS)]
        return np.concatenate([prompt[i : i + self.span] for i in starts], dtype=np.int32)

    def metadata(self) -> dict:
        recipe = dict(
            method="final_shared_w_down_relative_sgd",
            **asdict(self),
            spans=SPANS,
            labels_per_span=self.span // 2,
        )
        return dict(prompt_mlp=recipe, adapter_sha256=digest(recipe))


class _SharedDown(eqx.Module):
    """Keep the checkpoint projection and accumulate the per-row residual in FP32."""

    original: DenseMLP
    delta: jax.Array
    final: jax.Array | None

    def __call__(self, x, *, activation):
        output = self.original(x, activation=activation)

        def updated():
            gate = jnp.einsum("bsd,dm->bsm", x, self.original.w_gate)
            up = jnp.einsum("bsd,dm->bsm", x, self.original.w_up)
            features = (activation.to_jax_fn()(gate) * up).astype(jnp.float32)
            change = jnp.einsum("bsm,bmd->bsd", features, self.delta, precision=jax.lax.Precision.HIGHEST)
            return (output + change).astype(output.dtype)

        # Fitting calls the last block directly. Scoring retains the native layer scan.
        if self.final is None:
            return updated()
        return jax.lax.cond(self.final, updated, lambda: output)


class _ScoringModel(eqx.Module):
    base: Transformer
    deltas: tuple[jax.Array, ...]

    @property
    def config(self):
        return self.base.config

    @property
    def output_proj(self):
        return self.base.output_proj

    def __call__(self, tokens):
        depth = self.config.num_layers
        final = jnp.arange(depth) == depth - 1
        shared = self.base.stacked_blocks.stacked.shared
        assert shared is not None
        # Broadcast inside the score JIT so only one update per document enters it.
        branches = tuple(
            _SharedDown(layer, jnp.broadcast_to(change, (depth, *change.shape)), final)
            for layer, change in zip(shared, self.deltas, strict=True)
        )
        model = eqx.tree_at(lambda m: m.stacked_blocks.stacked.shared, self.base, branches)
        return model(tokens)


@eqx.filter_jit
def _fit(model: Transformer, tokens: jax.Array, active: jax.Array, rate: jax.Array):
    batch, length = tokens.shape
    span = length // SPANS
    count = span // 2
    segments = jnp.broadcast_to(jnp.arange(length) // span, tokens.shape)
    inputs = _frozen_prefix(model, tokens, segments)
    last = model.stacked_blocks.get_layer(-1)
    shared = last.shared
    if shared is None:
        raise ValueError("The pilot requires shared MLPs")
    zeros = tuple(
        reshard(jnp.zeros((batch, *layer.w_down.shape), jnp.float32), P(BATCH_AXES, None, None)) for layer in shared
    )
    # Separate the spans before shifting. No label crosses a segment boundary.
    labels = tokens.reshape(batch, SPANS, span)[:, :, -count:].reshape(batch, -1)
    weights = jnp.broadcast_to(active.astype(jnp.float32) / (SPANS * count), labels.shape)

    def objective(deltas):
        branches = tuple(_SharedDown(layer, d, None) for layer, d in zip(shared, deltas, strict=True))
        layer = eqx.tree_at(lambda block: block.shared, last, branches)
        hidden, _ = layer(
            inputs.hidden, inputs.mask, disable_rope=True, is_global=True, global_query_scale=inputs.query_scale
        )
        hidden = model.final_gated_norm(model.final_norm(hidden))
        predictors = hidden.reshape(batch, SPANS, span, -1)[:, :, -count - 1 : -1]
        # Sum the row means. Each row's deltas are distinct differentiation variables.
        return fused_linear_softmax_cross_entropy_loss(
            predictors.reshape(batch, SPANS * count, -1),
            model.output_proj,
            labels,
            weight=weights,
            reduction="sum",
            grad_in_forward_token_block_size=min(CE_BLOCK, SPANS * count),
            precision=jax.lax.Precision.HIGHEST,
        )

    gradients = jax.grad(objective)(zeros)
    norm = jnp.sqrt(sum(jnp.sum(jnp.square(g), axis=(1, 2)) for g in gradients))
    size = jnp.sqrt(sum(jnp.sum(jnp.square(layer.w_down.astype(jnp.float32))) for layer in shared))
    scale = -rate * size / jnp.where(norm > 0, norm, 1.0)
    return tuple(g * scale[:, None, None] for g in gradients), norm


def adapt(
    scorer: NativeScorer, prompts: Sequence[Sequence[int]], batch_size: int, step: PromptStep
) -> tuple[NativeScorer, np.ndarray]:
    """Return a batch-local scorer, leaving the native scorer and checkpoint untouched."""
    if scorer.query_params is not None or not isinstance(scorer.model, Transformer):
        raise ValueError("Start each batch from the unmodified native checkpoint")
    tokens = np.zeros((batch_size, SPANS * step.span), np.int32)
    for i, prompt in enumerate(prompts):
        tokens[i] = step.sample(prompt)
    active = np.arange(batch_size)[:, None] < len(prompts)
    with jax.set_mesh(scorer.mesh):
        ids, valid = (jax.device_put(x, scorer.sharding) for x in (tokens, active))
        rate = reshard(jnp.asarray(step.rate, jnp.float32), P())
        deltas, norms = jax.block_until_ready(_fit(scorer.model, ids, valid, rate))
    norms = np.asarray(norms)
    if not np.isfinite(norms).all() or norms[len(prompts) :].any():
        raise ValueError("Nonfinite prompt gradient or nonzero padding update")
    view = copy.copy(scorer)
    view.model = _ScoringModel(scorer.model, deltas)
    return view, norms


def score(scorer: NativeScorer, groups, batch_tokens: int, step: PromptStep) -> list[dict]:
    """Fit only on prompt IDs, then score each whole view with fixed parameters."""
    results = []
    metadata = step.metadata()
    for (width, targets), trials in sorted(groups.items()):
        batch_size = max(1, batch_tokens // width) * scorer.mesh.size
        for index, chunk in enumerate(batched(trials, batch_size)):
            start = time.monotonic()
            view, norms = adapt(scorer, [trial.prompt_ids for trial in chunk], batch_size, step)
            fitted = time.monotonic()
            inputs = pack(chunk, batch_size)
            logps, changes = predict(view, *inputs, guard=0, temperature=TEMPERATURE)
            if logps.shape != inputs[2].shape or not np.isfinite(logps).all() or logps.max() > 1e-4:
                raise ValueError("Invalid adapted probabilities")
            print(
                f"batch {index} shape {(batch_size, width, targets)} rows {len(chunk)} "
                f"fit {fitted - start:.3f} score {time.monotonic() - fitted:.3f}",
                flush=True,
            )
            for i, trial in enumerate(chunk):
                row = _conditional_record(
                    trial, logps[i], changes[i], guard=0, temperature=TEMPERATURE, token_losses=True
                )
                row.update(metadata, prompt_gradient_norm=float(norms[i]))
                results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampling", choices=("spread", "recent"), default="spread")
    parser.add_argument("--rate", type=float, choices=RATES, required=True)
    parser.add_argument("--history-guard", type=int, choices=(0,), default=0)
    parser.add_argument("--similarity-scale", type=float, choices=(TEMPERATURE,), default=TEMPERATURE)
    args = parse_args(parser=parser)
    if (
        args.stage != "ctx65k"
        or args.query_adapter
        or args.depth_ramp
        or args.uniform_ramp
        or args.continuous_cache
        or args.context_scales
    ):
        parser.error("Use native ctx65k weights and attention without other adapters")
    step = PromptStep(args.sampling, args.rate)
    sources = args.sources or ["book", "code"]
    conditions = args.conditions or [*CAPS, "full"]
    if set(sources) - set(NATURAL) or not {"4k", "full"} <= set(conditions) <= {*CAPS, "full"}:
        parser.error("Use book, code or agent with at least 4k and full")
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    dataset_hash, examples = read_examples(args.corpus, args.per_source, sources)
    if any(set(conditions) - ex.prompts.keys() for ex in examples):
        raise ValueError(f"Missing requested prompt for {conditions}")
    scorer, config, _ = load_scorer(args)
    groups = grouped_trials(scorer.tokenizer, examples, conditions)
    rows = score(scorer, groups, args.batch_tokens, step)
    metadata = dict(
        dataset_hash=dataset_hash,
        checkpoint=scorer.checkpoint,
        stage=args.stage,
        size=args.size,
        tokenizer_revision=TOKENIZER_REVISION,
        qk=args.qk,
        depth_ramp=args.depth_ramp,
        uniform_ramp=args.uniform_ramp,
        log_scaling_n_floor=config.log_scaling_n_floor,
        log_scaling_alpha=config.log_scaling_alpha,
        log_scaling_power=config.log_scaling_power,
    )
    with fs.open(key, "wt") as output:
        for row in rows:
            output.write(json.dumps({**row, **metadata}, allow_nan=False) + "\n")
    print("wrote", len(rows), args.out, flush=True)


if __name__ == "__main__":
    main()
