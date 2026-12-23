# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate one prompt-only SGD step on the native LM head, independently per document.

Use the standard measure flags and --history-guard {0,4096,16384}. For first
predictor p and guard g, the M=max(p-g,0) training pairs are (h[j], x[j+1])
for 0 <= j < M. No update uses any continuation token. All queries share this
fixed update and retain the model's native teacher-forced causal context.

Let H be these M final states, Q the scored states, W the output head,
E = one_hot(successors) - softmax(H W), and m = mean_j ||h[j]||². The step
on mean cross-entropy at learning rate R/m gives W' = W + R Hᵀ E / (M m).
Evaluate its exact logit change R (Q Hᵀ) E / (M m) using signed inner products.
The intercept-only control uses the same residuals and one constant unit feature,
giving R sum_j E[j] / M. Empty histories leave both distributions unchanged.

R = 65,536 * (0.003125, 0.0125, 0.05, 0.2, 0.8). Each coefficient is the
logit shift per unit residual from one exact, typical-norm match at 65,536 pairs.
"""

import argparse
import json
import math
from dataclasses import dataclass
from itertools import batched

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from rigging.filesystem.buckets import filesystem_for

from .analysis import NATURAL
from .continuous_cache import _scores_and_states
from .head_report import ARMS, RATES, add_guard
from .measure import _record, grouped_trials, load_scorer, pack, parse_args, read_examples
from .native import BATCH_AXES, TOKENIZER_REVISION, NativeScorer
from .residual_bias import BLOCK, _probabilities
from .residual_report import CAPS, GUARD


def _directions(hidden, tokens, queries, head, count, logits):
    """Compute both logit directions and the mean squared norm, using one projection per history tile."""
    batch, width = tokens.shape
    block = min(BLOCK, width)
    pad = (-width) % block
    states = jnp.pad(hidden, ((0, 0), (0, pad), (0, 0)))
    successors = jnp.pad(tokens[:, 1:], ((0, 0), (0, pad + 1)))
    rows = jnp.arange(batch)[:, None]
    columns = jnp.arange(block)[None, :]

    def add_block(i, totals):
        direction, intercept, squared_norm = totals
        start = i * block
        keep = start + columns < count[:, None]
        keys = jax.lax.dynamic_slice_in_dim(states, start, block, axis=1)
        ids = jax.lax.dynamic_slice_in_dim(successors, start, block, axis=1)
        keys = jnp.where(keep[..., None], keys, 0)
        ids = jnp.where(keep, ids, 0)
        # Form each signed residual before reducing, avoiding subtraction of large counts.
        with jax.default_matmul_precision("highest"):
            residual = -_probabilities(keys, head)
        residual = residual.at[rows, columns, ids].add(1.0)
        residual = jnp.where(keep[..., None], residual, 0.0)
        dots = jnp.einsum(
            "bqd,bkd->bqk", queries, keys, preferred_element_type=jnp.float32, precision=jax.lax.Precision.HIGHEST
        )
        direction += jnp.matmul(dots, residual, precision=jax.lax.Precision.HIGHEST)
        intercept += jnp.sum(residual, axis=1, keepdims=True)
        squared_norm += jnp.sum(jnp.square(keys.astype(jnp.float32)), axis=(1, 2))
        return direction, intercept, squared_norm

    initial = (jnp.zeros_like(logits), jnp.zeros_like(logits[:, :1]), jnp.zeros_like(count, dtype=jnp.float32))
    steps = (count.max() + block - 1) // block
    direction, intercept, squared_norm = jax.lax.fori_loop(0, steps, add_block, initial)
    denominator = jnp.maximum(count, 1).astype(jnp.float32)
    # A zero feature matrix has zero head gradient even when there are intercept observations.
    scale = jnp.where(squared_norm > 0, squared_norm, 1.0)
    return direction / scale[:, None, None], intercept / denominator[:, None, None], squared_norm / denominator


def _loss_grid(logits, direction, labels):
    """Normalize over the full vocabulary. Center at the target before multiplying by large rates."""
    centered = logits - jnp.take_along_axis(logits, labels[..., None], axis=-1)
    centered_step = direction - jnp.take_along_axis(direction, labels[..., None], axis=-1)

    def nll(rate):
        return jax.nn.logsumexp(centered + rate * centered_step, axis=-1)

    return jax.lax.map(nll, jnp.asarray(RATES, dtype=jnp.float32)).transpose(1, 2, 0)


def _losses_shard(hidden, tokens, positions, labels, head, guard):
    count = jnp.maximum(positions[:, 0] - guard, 0)
    queries = hidden[jnp.arange(len(hidden))[:, None], positions]
    logits = jnp.einsum(
        "bqd,dv->bqv", queries, head, preferred_element_type=jnp.float32, precision=jax.lax.Precision.HIGHEST
    )
    direction, intercept, norm = _directions(hidden, tokens, queries, head, count, logits)
    losses = jnp.stack([_loss_grid(logits, step, labels) for step in (direction, intercept)], axis=2)
    return losses, norm


@jax.jit
def _losses(hidden, tokens, positions, labels, head, guard):
    result = jax.shard_map(
        _losses_shard,
        mesh=get_abstract_mesh(),
        in_specs=(P(BATCH_AXES),) * 4 + (P(), P()),
        out_specs=(P(BATCH_AXES), P(BATCH_AXES)),
    )(hidden, tokens, positions, labels, reshard(head, P()), guard)
    return tuple(reshard(x, P()) for x in result)


@dataclass(frozen=True)
class Predictions:
    logps: np.ndarray
    delta_bits: np.ndarray
    count: np.ndarray
    mean_squared_norm: np.ndarray


def predict(
    scorer: NativeScorer, tokens: np.ndarray, positions: np.ndarray, targets: np.ndarray, *, guard: int = GUARD
) -> Predictions:
    """Keep native log probabilities and return bit-loss changes [batch, targets, arm, rate]."""
    if guard < 0:
        raise ValueError("The history guard must be nonnegative")
    count = np.maximum(positions[:, 0] - guard, 0)
    delta = np.zeros((*positions.shape, len(ARMS), len(RATES)), dtype=np.float64)
    if not count.any():
        return Predictions(
            scorer.score(tokens, positions, targets), delta, count, np.zeros_like(count, dtype=np.float64)
        )
    # Retain the native projection shape. Discard complete trailing padding blocks
    # only for the more expensive target-by-vocabulary update.
    last = int(np.flatnonzero(positions.any(axis=0))[-1])
    n = min(positions.shape[1], 1 << last.bit_length())
    with jax.set_mesh(scorer.mesh):
        ids, indices, labels = scorer._inputs(tokens, positions, targets)
        native, hidden = _scores_and_states(scorer.scoring_model, ids, indices, labels)
        losses, norm = _losses(hidden, ids, indices[:, :n], labels[:, :n], scorer.model.output_proj, guard)
        logps = np.asarray(native)
        mean_squared_norm = np.asarray(norm, dtype=np.float64)
        adjusted = np.asarray(losses, dtype=np.float64)
    if not np.isfinite(mean_squared_norm).all() or not np.isfinite(adjusted).all():
        raise ValueError("Nonfinite head step")
    active = (count[:, None] > 0) & (positions[:, :n] >= positions[:, :1])
    change = (adjusted + logps[:, :n, None, None]) / math.log(2)
    delta[:, :n] = np.where(active[..., None, None], change, 0.0)
    delta[mean_squared_norm == 0, :, 0, :] = 0
    return Predictions(logps, delta, count, mean_squared_norm)


def score(
    scorer: NativeScorer, groups, batch_tokens: int, *, guard: int = GUARD, token_losses: bool = False
) -> list[dict]:
    """Run the frozen native checkpoint once per batch and evaluate every rate on the same outputs."""
    results = []
    for (width, _), trials in sorted(groups.items()):
        batch_size = max(1, batch_tokens // width) * scorer.mesh.size
        print("scoring", len(trials), width, batch_size, flush=True)
        for chunk in batched(trials, batch_size):
            inputs = pack(chunk, batch_size)
            batch = predict(scorer, *inputs, guard=guard)
            if batch.logps.shape != inputs[2].shape or not np.isfinite(batch.logps).all() or batch.logps.max() > 1e-4:
                raise ValueError("Invalid native predictions")
            for i, trial in enumerate(chunk):
                row = _record(trial, batch.logps[i], None, token_losses)
                delta = batch.delta_bits[i, : len(trial.target_ids)]
                row["head_step"] = dict(
                    guard=guard,
                    arms=ARMS,
                    rates=RATES,
                    count=int(batch.count[i]),
                    mean_squared_norm=float(batch.mean_squared_norm[i]),
                    delta_bits=delta.sum(axis=0).tolist(),
                )
                if token_losses:
                    row["head_step"]["token_delta_bits"] = delta.tolist()
                results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_guard(parser)
    args = parse_args(parser=parser)
    if args.stage == "qwen" or args.continuous_cache or args.context_scales:
        raise ValueError("Use a native checkpoint without additional logit interventions")
    sources = args.sources or ["book", "code"]
    conditions = args.conditions or [*CAPS, "full"]
    if set(sources) - set(NATURAL) or not {"4k", "16k", "full"} <= set(conditions) <= {*CAPS, "full"}:
        raise ValueError("Use book, code or agent with 4k, 16k, optional 32k and full")
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    digest, examples = read_examples(args.corpus, args.per_source, sources)
    scorer, config, _ = load_scorer(args)
    groups = grouped_trials(scorer.tokenizer, examples, conditions)
    rows = score(scorer, groups, args.batch_tokens, guard=args.history_guard, token_losses=args.token_losses)
    with fs.open(key, "wt") as output:
        for row in rows:
            row.update(
                dataset_hash=digest,
                checkpoint=scorer.checkpoint,
                stage=args.stage,
                size=args.size,
                tokenizer_revision=TOKENIZER_REVISION,
                qk=args.qk,
                depth_ramp=args.depth_ramp,
                uniform_ramp=args.uniform_ramp,
                adapter_sha256=args.adapter_sha256,
                log_scaling_n_floor=config.log_scaling_n_floor,
                log_scaling_alpha=config.log_scaling_alpha,
                log_scaling_power=config.log_scaling_power,
            )
            output.write(json.dumps(row, allow_nan=False) + "\n")
    print("wrote", len(rows), args.out, flush=True)


if __name__ == "__main__":
    main()
