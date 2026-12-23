# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit one regularized Newton step on each prompt before scoring its continuation.

For first target predictor p, calibrate on predictors p-512 through p-1
using only pairs j < p-512 in both count banks. The last calibration label
is x[p], the last prompt token. Rebuild the banks with j < p and freeze both
fits for all scored targets. Each context cap uses only its own prompt.

Use native measure options and --coefficient .125 or .25. All token losses
are included. Run newton_report for the paired comparison and parameter
summaries, or conditional_ensemble --history-guard 0 for the fixed controls.
"""

import argparse
import json
import math
from dataclasses import dataclass
from itertools import batched

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, get_abstract_mesh, reshard
from jax.sharding import PartitionSpec as P
from rigging.filesystem.buckets import filesystem_for

from .analysis import NATURAL
from .conditional_bias import _biases, _conditional_record
from .conditional_ensemble import BLEND_ARMS
from .conditional_report import ARMS, TEMPERATURE
from .continuous_cache import _scores_and_states
from .measure import Trial, add_global_kv, grouped_trials, load_scorer, pack, parse_args, read_examples
from .native import BATCH_AXES, TOKENIZER_REVISION, NativeScorer
from .newton_scores import FEATURES, HOLDOUT, RIDGES
from .residual_bias import _probabilities
from .residual_report import CAPS

TILE = 32


def _moments_shard(hidden, tokens, first, head, coefficient):
    """Return per-document log-likelihood gradients and negative Hessians in nats."""
    batch = len(hidden)
    rows = jnp.arange(batch)[:, None]
    count = jnp.maximum(first - HOLDOUT, 0)
    # Empty and padded rows can only read index zero. Their empty banks give zero features.
    positions = jnp.where(count[:, None] > 0, count[:, None] + jnp.arange(HOLDOUT), 0)
    labels = tokens[rows, jnp.where(count[:, None] > 0, positions + 1, 0)]
    global_bias, local_bias = _biases(hidden, tokens, positions, head, count, TEMPERATURE)

    def moments(i):
        def tile(values):
            return jax.lax.dynamic_slice_in_dim(values, i * TILE, TILE, axis=1)

        g = global_bias
        c = tile(local_bias)
        p = _probabilities(hidden[rows, tile(positions)], head)
        scaled = p * jnp.exp(coefficient * g + coefficient * c)
        r = scaled / jnp.sum(scaled, axis=-1, keepdims=True)
        # Negative deviations keep their sign. The prior on all four columns
        # therefore reproduces the fixed two-coefficient correction.
        features = jnp.stack(
            [
                jnp.broadcast_to(jnp.maximum(g, 0), c.shape),
                jnp.broadcast_to(jnp.minimum(g, 0), c.shape),
                jnp.maximum(c, 0),
                jnp.minimum(c, 0),
            ],
            axis=-1,
        )
        mean = jnp.sum(r[..., None] * features, axis=2)
        observed = features[rows, jnp.arange(TILE)[None, :], tile(labels)]
        centered = features - mean[:, :, None, :]
        covariance = jnp.einsum("bqvf,bqvd->bfd", centered, r[..., None] * centered, precision=jax.lax.Precision.HIGHEST)
        return jnp.sum(observed - mean, axis=1), covariance

    gradients, curvatures = jax.lax.map(moments, jnp.arange(HOLDOUT // TILE))
    return gradients.sum(axis=0), curvatures.sum(axis=0)


@jax.jit
def _moments(hidden, tokens, first, head, coefficient):
    # Selecting a single start index drops the batch sharding on singleton batches.
    first = reshard(first, P(BATCH_AXES))
    result = jax.shard_map(
        _moments_shard,
        mesh=get_abstract_mesh(),
        in_specs=(P(BATCH_AXES),) * 3 + (P(), P()),
        out_specs=(P(BATCH_AXES), P(BATCH_AXES)),
    )(hidden, tokens, first, reshard(head, P()), coefficient)
    return tuple(reshard(x, P()) for x in result)


def solve(gradient: np.ndarray, curvature: np.ndarray, coefficient: float) -> np.ndarray:
    """Solve both tiny positive-definite systems per row in FP64, clipping after the update."""
    g = np.asarray(gradient, dtype=np.float64)
    h = np.asarray(curvature, dtype=np.float64)
    if not np.isfinite(g).all() or not np.isfinite(h).all():
        raise ValueError("Nonfinite calibration moments")
    system = h[:, None] + np.asarray(RIDGES)[None, :, None, None] * np.eye(len(FEATURES))
    update = np.linalg.solve(system, g[:, None, :, None])[..., 0]
    if not np.isfinite(update).all():
        raise ValueError("Nonfinite calibration update")
    return np.clip(coefficient + update, 0.0, 0.5).astype(np.float32)


def _score_shard(hidden, tokens, positions, labels, head, fitted):
    """Share full-prompt counts and normalized target predictions among fixed and fitted arms."""
    count = positions[:, 0]
    g, c = _biases(hidden, tokens, positions, head, count, TEMPERATURE)
    p = _probabilities(hidden[jnp.arange(len(hidden))[:, None], positions], head)

    def change(theta):
        a, b, d, e = (theta[:, i, None, None] for i in range(len(FEATURES)))
        bias = jnp.where(g >= 0, a, b) * g + jnp.where(c >= 0, d, e) * c
        normalizer = jnp.sum(p * jnp.exp(bias), axis=-1)
        value = jnp.take_along_axis(bias, labels[..., None], axis=-1)[..., 0]
        return jnp.log(normalizer) - value

    fixed = jnp.repeat(jnp.asarray(tuple(ARMS.values()), dtype=jnp.float32), 2, axis=1)
    fixed = jnp.broadcast_to(fixed, (len(hidden), *fixed.shape))
    settings = jnp.concatenate((fixed, fitted), axis=1)
    changes = jax.lax.map(change, settings.swapaxes(0, 1)).transpose(1, 2, 0)
    active = (count[:, None] > 0) & (positions >= count[:, None])
    return jnp.where(active[..., None], changes, 0.0)


@jax.jit
def _score(hidden, tokens, positions, labels, head, fitted):
    result = jax.shard_map(
        _score_shard,
        mesh=get_abstract_mesh(),
        in_specs=(P(BATCH_AXES),) * 4 + (P(), P(BATCH_AXES)),
        out_specs=P(BATCH_AXES),
    )(hidden, tokens, positions, labels, reshard(head, P()), fitted)
    return reshard(result, P())


@dataclass(frozen=True)
class Predictions:
    logps: np.ndarray
    fixed: np.ndarray
    delta_bits: np.ndarray
    theta: np.ndarray


def predict(
    scorer: NativeScorer, tokens: np.ndarray, positions: np.ndarray, targets: np.ndarray, *, coefficient: float
) -> Predictions:
    """Run one native forward pass and two banks, transferring only moments and token losses."""
    if coefficient not in BLEND_ARMS:
        raise ValueError("Choose a supported prior coefficient")
    last = int(np.flatnonzero(positions.any(axis=0)).max(initial=0))
    n = min(positions.shape[1], 1 << last.bit_length())
    delta = np.zeros((*positions.shape, len(ARMS) + len(RIDGES)), np.float64)
    theta = np.full((len(tokens), len(RIDGES), len(FEATURES)), coefficient, np.float32)
    with jax.set_mesh(scorer.mesh):
        ids, indices, labels = scorer._inputs(tokens, positions, targets)
        logps, hidden = _scores_and_states(scorer.scoring_model, ids, indices, labels)
        head = scorer.model.output_proj
        if positions[:, 0].max() > HOLDOUT:
            theta = solve(*_moments(hidden, ids, indices[:, 0], head, coefficient), coefficient)
        if positions[:, 0].max() > 0:
            fitted = jax.device_put(theta, NamedSharding(scorer.mesh, P(BATCH_AXES, None, None)))
            changes = _score(hidden, ids, indices[:, :n], labels[:, :n], head, fitted)
            delta[:, :n] = np.asarray(changes, dtype=np.float64) / math.log(2)
    logps = np.asarray(logps)
    if logps.shape != targets.shape or not np.isfinite(logps).all() or logps.max() > 1e-4:
        raise ValueError("Invalid native predictions")
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite calibrated changes")
    return Predictions(logps, delta[..., : len(ARMS)], delta[..., len(ARMS) :], theta)


def _record(trial: Trial, batch: Predictions, i: int, coefficient: float) -> dict:
    row = _conditional_record(trial, batch.logps[i], batch.fixed[i], guard=0, temperature=TEMPERATURE, token_losses=True)
    delta = batch.delta_bits[i, : len(trial.target_ids)]
    bank = max(0, len(trial.prompt_ids) - 1 - HOLDOUT)
    row["newton"] = dict(
        coefficient=coefficient,
        ridges=RIDGES,
        features=FEATURES,
        bank=bank,
        labels=HOLDOUT if bank else 0,
        theta=batch.theta[i].tolist(),
        token_delta_bits=delta.tolist(),
        delta_bits=delta.sum(axis=0).tolist(),
    )
    return row


def score(scorer: NativeScorer, groups, batch_tokens: int, *, coefficient: float) -> list[dict]:
    """Score documents independently, retaining the six fixed controls and both fitted variants."""
    results = []
    for (width, _), trials in sorted(groups.items()):
        batch_size = max(1, batch_tokens // width) * scorer.mesh.size
        print("scoring", len(trials), width, batch_size, flush=True)
        for chunk in batched(trials, batch_size):
            predictions = predict(scorer, *pack(chunk, batch_size), coefficient=coefficient)
            results.extend(_record(trial, predictions, i, coefficient) for i, trial in enumerate(chunk))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_global_kv(parser)
    parser.add_argument("--coefficient", type=float, choices=tuple(BLEND_ARMS), required=True)
    parser.add_argument("--history-guard", type=int, choices=(0,), default=0)
    parser.add_argument("--similarity-scale", type=float, choices=(TEMPERATURE,), default=TEMPERATURE)
    args = parse_args(parser=parser)
    if args.stage == "qwen" or args.continuous_cache or args.context_scales:
        raise ValueError("Use a native checkpoint without additional logit interventions")
    sources = args.sources or ["book", "code"]
    conditions = args.conditions or [*CAPS, "full"]
    if set(sources) - set(NATURAL) or not {"4k", "full"} <= set(conditions) <= {*CAPS, "full"}:
        raise ValueError("Use book, code or agent with at least 4k and full")
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    digest, examples = read_examples(args.corpus, args.per_source, sources)
    scorer, config, _ = load_scorer(args)
    groups = grouped_trials(scorer.tokenizer, examples, conditions)
    rows = score(scorer, groups, args.batch_tokens, coefficient=args.coefficient)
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
            row.update(scorer.kv_metadata)
            output.write(json.dumps(row, allow_nan=False) + "\n")
    print("wrote", len(rows), args.out, flush=True)


if __name__ == "__main__":
    main()
