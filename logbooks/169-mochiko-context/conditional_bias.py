# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score document residuals conditioned on the current causal predictor state.

Use the native measure flags. Each row holds exactly one document. Its bank
contains (h[j], x[j+1]) with j < first_predictor - history_guard, frozen throughout
the continuation. The conditional counts have total mass equal to the effective
sample size of the cosine kernel. With --token-losses, token_bits holds native
losses and conditional.token_delta_bits holds changes [target, arm] in ARMS
order. Use --conditions 4k full for just the two views in conditional_ensemble.
For 262K books use --token-losses --history-guard 0 --conditions 4k 64k full
or include 16k, 32k and 128k when those prompts are available.
Add --entropy-coefficient 0.125 or 0.25 with --token-losses to record the
entropy of one corrected predictive distribution per target for entropy_gate.
"""

import argparse
import json
import math
from functools import partial
from itertools import batched

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from rigging.filesystem.buckets import filesystem_for

from .analysis import NATURAL
from .conditional_ensemble import BLEND_ARMS, LONG_CAPS
from .conditional_report import ARMS, TEMPERATURE, add_controls
from .continuous_cache import _scores_and_states
from .measure import Trial, _record, add_global_kv, grouped_trials, load_scorer, pack, parse_args, read_examples
from .native import BATCH_AXES, TOKENIZER_REVISION, NativeScorer
from .residual_bias import BLOCK, _probabilities
from .residual_report import CAPS, GUARD, SMOOTHING


def _weights(hidden, positions, valid, temperature):
    states = hidden.astype(jnp.float32)
    norm = jnp.sum(jnp.square(states), axis=-1, keepdims=True)
    unit = states * jax.lax.rsqrt(jnp.where(norm > 0, norm, 1.0))
    queries = unit[jnp.arange(len(hidden))[:, None], positions]
    cosine = jnp.einsum("bqd,bsd->bqs", queries, unit, precision=jax.lax.Precision.HIGHEST)
    # For u=exp(temperature*cosine) the exponent is bounded. A single reduction pair
    # gives softmax times 1/sum(softmax**2), including zero mass for empty banks.
    u = jnp.where(valid[:, None, :], jnp.exp(temperature * cosine), 0.0)
    square_sum = jnp.sum(jnp.square(u), axis=-1, keepdims=True)
    return u * (jnp.sum(u, axis=-1, keepdims=True) / jnp.where(square_sum > 0, square_sum, 1.0))


def _biases(hidden, tokens, positions, head, count, temperature):
    width = tokens.shape[1]
    vocab = head.shape[1]
    block = min(BLOCK, width)
    valid = jnp.arange(width)[None, :] < count[:, None]
    weights = _weights(hidden, positions, valid, temperature)

    def observed(ids, w):
        return jnp.zeros((w.shape[0], vocab), dtype=jnp.float32).at[:, ids[1:]].add(w[:, :-1])

    global_observed = jax.vmap(observed)(tokens, valid[:, None, :].astype(jnp.float32))
    conditional_observed = jax.vmap(observed)(tokens, weights)
    # Padding prevents dynamic_slice from shifting an incomplete final block left.
    pad = (-width) % block
    hidden = jnp.pad(hidden, ((0, 0), (0, pad), (0, 0)))
    weights = jnp.pad(weights, ((0, 0), (0, 0), (0, pad)))

    def add_block(i, totals):
        global_total, conditional_total = totals
        start = i * block
        states = jax.lax.dynamic_slice_in_dim(hidden, start, block, axis=1)
        probabilities = _probabilities(states, head)
        keep = start + jnp.arange(block)[None, :] < count[:, None]
        global_total += jnp.sum(jnp.where(keep[..., None], probabilities, 0.0), axis=1, keepdims=True)
        tile = jax.lax.dynamic_slice_in_dim(weights, start, block, axis=2)
        conditional_total += jnp.matmul(tile, probabilities, precision=jax.lax.Precision.HIGHEST)
        return global_total, conditional_total

    steps = (count.max() + block - 1) // block
    initial = (jnp.zeros_like(global_observed), jnp.zeros_like(conditional_observed))
    global_expected, conditional_expected = jax.lax.fori_loop(0, steps, add_block, initial)
    global_bias = jnp.log((global_observed + SMOOTHING) / (global_expected + SMOOTHING))
    conditional_bias = jnp.log((conditional_observed + SMOOTHING) / (conditional_expected + SMOOTHING))
    return global_bias, conditional_bias


def _changes_shard(hidden, tokens, positions, labels, head, guard, temperature=TEMPERATURE, *, entropy_coefficient=None):
    count = jnp.maximum(positions[:, 0] - guard, 0)
    global_bias, conditional_bias = _biases(hidden, tokens, positions, head, count, temperature)
    queries = hidden[jnp.arange(len(hidden))[:, None], positions]
    p = _probabilities(queries, head)

    def change(coefficients):
        bias = coefficients[0] * global_bias + coefficients[1] * conditional_bias
        normalizer = jnp.sum(p * jnp.exp(bias), axis=-1)
        label_bias = jnp.take_along_axis(bias, labels[..., None], axis=-1)[..., 0]
        return jnp.log(normalizer) - label_bias

    # Sequential reductions avoid a [batch, query, vocab, setting] allocation.
    coefficients = jnp.asarray(tuple(ARMS.values()), dtype=jnp.float32)
    changes = jax.lax.map(change, coefficients).transpose(1, 2, 0)
    active = (count[:, None] > 0) & (positions >= positions[:, :1])
    changes = jnp.where(active[..., None], changes, 0.0)
    if entropy_coefficient is None:
        return changes
    # The same frozen prompt bank and current predictor determine all vocabulary
    # probabilities before the next token is observed. An empty bank has zero bias.
    bias = entropy_coefficient * global_bias + entropy_coefficient * conditional_bias
    scaled = p * jnp.exp(bias)
    corrected = scaled / jnp.sum(scaled, axis=-1, keepdims=True)
    entropy = jnp.sum(jax.scipy.special.entr(corrected), axis=-1, keepdims=True)
    return jnp.concatenate((changes, entropy), axis=-1)


@partial(jax.jit, static_argnames=("entropy_coefficient",))
def _changes(hidden, tokens, positions, labels, head, guard, temperature, entropy_coefficient):
    result = jax.shard_map(
        partial(_changes_shard, entropy_coefficient=entropy_coefficient),
        mesh=get_abstract_mesh(),
        in_specs=(P(BATCH_AXES),) * 4 + (P(), P(), P()),
        out_specs=P(BATCH_AXES),
    )(hidden, tokens, positions, labels, reshard(head, P()), guard, temperature)
    return reshard(result, P())


def predict(
    scorer: NativeScorer,
    tokens: np.ndarray,
    positions: np.ndarray,
    targets: np.ndarray,
    *,
    guard: int = GUARD,
    temperature: float = TEMPERATURE,
    entropy_coefficient: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return native log probabilities and loss changes in bits in ARMS order.

    With entropy_coefficient, the final extra column is corrected entropy in bits.
    """
    if guard < 0:
        raise ValueError("The history guard must be nonnegative")
    if entropy_coefficient is not None and entropy_coefficient not in BLEND_ARMS:
        raise ValueError("Choose a supported blend coefficient for entropy")
    width = len(ARMS) + int(entropy_coefficient is not None)
    changes = np.zeros((*positions.shape, width), dtype=np.float64)
    if entropy_coefficient is None and positions[:, 0].max() <= guard:
        return scorer.score(tokens, positions, targets), changes
    # Keep the native projection shape. Skip whole padded query tiles in the
    # conditional calculation, which retains a vocabulary vector per query.
    last = int(np.flatnonzero(positions.any(axis=0)).max(initial=0))
    n = min(positions.shape[1], 1 << last.bit_length())
    with jax.set_mesh(scorer.mesh):
        ids, indices, labels = scorer._inputs(tokens, positions, targets)
        logps, hidden = _scores_and_states(scorer.scoring_model, ids, indices, labels)
        delta = _changes(
            hidden, ids, indices[:, :n], labels[:, :n], scorer.model.output_proj, guard, temperature, entropy_coefficient
        )
        changes[:, :n] = np.asarray(delta, dtype=np.float64) / math.log(2)
    if not np.isfinite(changes).all():
        raise ValueError("Nonfinite conditional changes")
    return np.asarray(logps), changes


def _conditional_record(
    trial: Trial,
    logps: np.ndarray,
    changes: np.ndarray,
    *,
    guard: int,
    temperature: float,
    token_losses: bool,
    entropy_coefficient: float | None = None,
) -> dict:
    row = _record(trial, logps, None, token_losses)
    delta = changes[: len(trial.target_ids), : len(ARMS)]
    row["conditional"] = dict(
        guard=guard,
        smoothing=SMOOTHING,
        temperature=temperature,
        arms=ARMS,
        bank=max(0, len(trial.prompt_ids) - 1 - guard),
        delta_bits=dict(zip(ARMS, delta.sum(axis=0).tolist(), strict=True)),
    )
    if token_losses:
        row["conditional"]["token_delta_bits"] = delta.tolist()
    if entropy_coefficient is not None:
        row["conditional"]["entropy_coefficient"] = entropy_coefficient
        row["conditional"]["entropy_bits"] = changes[: len(trial.target_ids), len(ARMS)].tolist()
    return row


def score(
    scorer: NativeScorer,
    groups,
    batch_tokens: int,
    *,
    guard: int,
    temperature: float,
    token_losses: bool = False,
    entropy_coefficient: float | None = None,
) -> list[dict]:
    """Score all six interventions from one model pass per batch."""
    results = []
    for (width, _), trials in sorted(groups.items()):
        batch_size = max(1, batch_tokens // width) * scorer.mesh.size
        print("scoring", len(trials), width, batch_size, flush=True)
        for chunk in batched(trials, batch_size):
            inputs = pack(chunk, batch_size)
            logps, changes = predict(
                scorer, *inputs, guard=guard, temperature=temperature, entropy_coefficient=entropy_coefficient
            )
            if logps.shape != inputs[2].shape or not np.isfinite(logps).all() or logps.max() > 1e-4:
                raise ValueError("Invalid native predictions")
            results.extend(
                _conditional_record(
                    trial,
                    logps[i],
                    changes[i],
                    guard=guard,
                    temperature=temperature,
                    token_losses=token_losses,
                    entropy_coefficient=entropy_coefficient,
                )
                for i, trial in enumerate(chunk)
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_global_kv(parser)
    add_controls(parser)
    parser.add_argument("--entropy-coefficient", type=float, choices=tuple(BLEND_ARMS))
    args = parse_args(parser=parser)
    if args.entropy_coefficient is not None and not args.token_losses:
        raise ValueError("--entropy-coefficient requires --token-losses")
    if args.stage == "qwen" or args.continuous_cache or args.context_scales:
        raise ValueError("Use a native checkpoint without additional logit interventions")
    sources = args.sources or ["book", "code"]
    conditions = args.conditions or [*CAPS, "full"]
    required = {"4k", "full"} if args.token_losses else {"4k", "16k", "full"}
    extended = set(conditions).intersection(LONG_CAPS)
    if extended and (not args.token_losses or args.history_guard != 0):
        raise ValueError("Use --token-losses --history-guard 0 for 64k and 128k views")
    if set(sources) - set(NATURAL) or not required <= set(conditions) <= {*CAPS, *LONG_CAPS, "full"}:
        raise ValueError(f"Use book, code or agent with at least {sorted(required)}")
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    digest, examples = read_examples(args.corpus, args.per_source, sources)
    if extended and any(set(conditions) - ex.prompts.keys() for ex in examples):
        raise ValueError(f"Missing a requested prompt in the 262K panel for {conditions}")
    scorer, config, _ = load_scorer(args)
    groups = grouped_trials(scorer.tokenizer, examples, conditions)
    rows = score(
        scorer,
        groups,
        args.batch_tokens,
        guard=args.history_guard,
        temperature=args.similarity_scale,
        token_losses=args.token_losses,
        entropy_coefficient=args.entropy_coefficient,
    )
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
