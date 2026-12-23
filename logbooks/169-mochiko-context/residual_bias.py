# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply a document's observed vs expected token counts to its native next-token logits.

For first predictor p, the shared bank contains (h[j], token[j+1]) for j < p - GUARD.
It stays frozen through the continuation. No counts, states or token IDs leave the worker.
"""

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import batched

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from rigging.filesystem.buckets import filesystem_for

from .analysis import NATURAL, SEED, Key
from .continuous_cache import _scores_and_states
from .measure import Trial, _record, grouped_trials, load_scorer, pack, parse_args, read_examples
from .native import BATCH_AXES, TOKENIZER_REVISION, NativeScorer
from .residual_report import CAPS, GUARD, SMOOTHING, STRENGTHS

BLOCK = 256


def _probabilities(states, head):
    logits = jnp.einsum("btd,dv->btv", states, head, preferred_element_type=jnp.float32)
    return jax.nn.softmax(logits, axis=-1)


def _bank_shard(hidden, tokens, positions, head, guard):
    batch, width = tokens.shape
    block = min(BLOCK, width)
    count = jnp.maximum(positions[:, 0] - guard, 0)
    valid = jnp.arange(width - 1)[None, :] < count[:, None]
    observed = jax.vmap(lambda ids, w: jnp.bincount(ids, weights=w, length=head.shape[1]))(
        tokens[:, 1:], valid.astype(jnp.float32)
    )

    def add_block(i, total):
        start = i * block
        states = jax.lax.dynamic_slice_in_dim(hidden, start, block, axis=1)
        probabilities = _probabilities(states, head)
        keep = start + jnp.arange(block)[None, :] < count[:, None]
        return total + jnp.sum(jnp.where(keep[:, :, None], probabilities, 0.0), axis=1)

    steps = (count.max() + block - 1) // block
    expected = jax.lax.fori_loop(0, steps, add_block, jnp.zeros_like(observed))
    bias = jnp.log((observed + SMOOTHING) / (expected + SMOOTHING))
    return hidden[jnp.arange(batch)[:, None], positions], bias


@jax.jit
def _bank(hidden, tokens, positions, head, guard):
    return jax.shard_map(
        _bank_shard,
        mesh=get_abstract_mesh(),
        in_specs=(P(BATCH_AXES),) * 3 + (P(), P()),
        out_specs=(P(BATCH_AXES), P(BATCH_AXES)),
    )(hidden, tokens, positions, reshard(head, P()), guard)


def _effect_shard(queries, labels, biases, head):
    # For each bias b, NLL changes by log E_p exp(lambda*b) - lambda*b[y].
    # The derivative at zero is E_p b - b[y]. Use one normalized native distribution for all settings.
    strengths = jnp.asarray(STRENGTHS, dtype=jnp.float32)
    features = jnp.concatenate((biases[..., None], jnp.exp(biases[..., None] * strengths)), axis=-1)
    p = _probabilities(queries, head)
    means = jnp.einsum("btv,bvck->btck", p, features, precision=jax.lax.Precision.HIGHEST)
    observed = biases[jnp.arange(labels.shape[0])[:, None], labels, :, None]
    slope = means[..., :1] - observed
    delta = jnp.log(means[..., 1:]) - strengths * observed
    active = jnp.any(biases != 0, axis=1)
    return jnp.where(active[:, None, :, None], jnp.concatenate((slope, delta), axis=-1), 0.0)


@jax.jit
def _effects(queries, labels, biases, head):
    result = jax.shard_map(
        _effect_shard,
        mesh=get_abstract_mesh(),
        in_specs=(P(BATCH_AXES),) * 3 + (P(),),
        out_specs=P(BATCH_AXES),
    )(queries, labels, biases, reshard(head, P()))
    return reshard(result, P())


@dataclass(frozen=True)
class Predictions:
    logps: np.ndarray
    queries: jax.Array
    labels: jax.Array
    bias: np.ndarray


def predict(
    scorer: NativeScorer, tokens: np.ndarray, positions: np.ndarray, targets: np.ndarray, *, guard: int = GUARD
) -> Predictions:
    """Keep the native BF16 boundary. Retain only target states and one vocabulary vector per document."""
    with jax.set_mesh(scorer.mesh):
        ids, indices, labels = scorer._inputs(tokens, positions, targets)
        logps, hidden = _scores_and_states(scorer.scoring_model, ids, indices, labels)
        queries, bias = _bank(hidden, ids, indices, scorer.model.output_proj, guard)
        return Predictions(np.asarray(logps), queries, labels, np.asarray(bias))


def effects(scorer: NativeScorer, batch: Predictions, permuted: np.ndarray) -> np.ndarray:
    """Return bit-loss slopes and deltas [batch, targets, own/permuted, derivative/strengths]."""
    with jax.set_mesh(scorer.mesh):
        biases = jax.device_put(np.stack((batch.bias, permuted), axis=-1), scorer.sharding)
        change = _effects(batch.queries, batch.labels, biases, scorer.model.output_proj)
        result = np.asarray(change, dtype=np.float64) / math.log(2)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite residual effects")
    return result


def _key(trial: Trial) -> Key:
    return trial.example.source, trial.example.uid, trial.condition


def _donors(banks: dict[Key, np.ndarray]) -> dict[Key, Key]:
    """Cycle through a fixed shuffle separately for each domain and window."""
    cohorts: dict[tuple[str, str], list[Key]] = defaultdict(list)
    for key in sorted(banks):
        source, _, condition = key
        cohorts[source, condition].append(key)
    donors: dict[Key, Key] = {}
    for cohort in cohorts.values():
        if len(cohort) < 2:
            raise ValueError("The permutation control needs two active documents per source and window")
        np.random.default_rng(SEED).shuffle(cohort)
        donors.update(zip(cohort, cohort[1:] + cohort[:1], strict=True))
    return donors


def score(scorer: NativeScorer, groups, batch_tokens: int, *, token_losses: bool = False) -> list[dict]:
    """Score once per document. Reuse the same queries to score the same-domain permutation."""
    results, banks, pending = {}, {}, []
    for (width, _), trials in sorted(groups.items()):
        batch_size = max(1, batch_tokens // width) * scorer.mesh.size
        print("scoring", len(trials), width, batch_size, flush=True)
        for chunk in batched(trials, batch_size):
            inputs = pack(chunk, batch_size)
            if inputs[1][:, 0].max() <= GUARD:
                logps = scorer.score(*inputs)
            else:
                batch = predict(scorer, *inputs)
                pending.append((chunk, batch))
                logps = batch.logps
                for i, trial in enumerate(chunk):
                    if inputs[1][i, 0] > GUARD:
                        banks[_key(trial)] = batch.bias[i]
            if logps.shape != inputs[2].shape or not np.isfinite(logps).all() or logps.max() > 1e-4:
                raise ValueError("Invalid native predictions")
            for i, trial in enumerate(chunk):
                row = _record(trial, logps[i], None, token_losses)
                row["residual"] = dict(
                    guard=GUARD,
                    smoothing=SMOOTHING,
                    strengths=STRENGTHS,
                    bank=max(0, len(trial.prompt_ids) - 1 - GUARD),
                    donor=None,
                    slope_bits=[0.0, 0.0],
                    delta_bits=np.zeros((2, len(STRENGTHS))).tolist(),
                )
                if _key(trial) in results:
                    raise ValueError("Duplicate document in the same condition")
                results[_key(trial)] = row
    donors = _donors(banks)
    for chunk, batch in pending:
        foreign = np.zeros_like(batch.bias)
        for i, trial in enumerate(chunk):
            if donor := donors.get(_key(trial)):
                foreign[i] = banks[donor]
                results[_key(trial)]["residual"]["donor"] = donor[1]
        changes = effects(scorer, batch, foreign)
        for i, trial in enumerate(chunk):
            totals = changes[i, : len(trial.target_ids)].sum(axis=0)
            results[_key(trial)]["residual"].update(slope_bits=totals[:, 0].tolist(), delta_bits=totals[:, 1:].tolist())
    return list(results.values())


def main():
    args = parse_args()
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
    rows = score(scorer, groups, args.batch_tokens, token_losses=args.token_losses)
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
