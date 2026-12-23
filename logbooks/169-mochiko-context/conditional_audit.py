# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit conditional document biases with causal suffix changes and independent sampled distributions."""

import argparse
import json
import time
from itertools import batched

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from rigging.filesystem.buckets import filesystem_for
from scipy.special import log_softmax, softmax

from .cache_audit import LOGP_TOL, SOURCES, WIDTH
from .conditional_bias import _changes_shard, predict
from .conditional_report import ARMS, TEMPERATURE, add_controls
from .continuous_cache import _scores_and_states
from .measure import grouped_trials, load_scorer, pack, parse_args, read_examples
from .native import TOKENIZER_REVISION, NativeScorer
from .residual_audit import EFFECT_TOL_BITS, _max_error
from .residual_report import GUARD, SMOOTHING

MASS_TOL = 3e-5
LN2 = np.log(2.0)
_fixed_changes = jax.jit(_changes_shard)


@jax.jit
def _cosines(row, indices):
    # Dot the unnormalized vectors first, independently of the production unit-vector code.
    states = row[0].astype(jnp.float32)
    dots = jnp.matmul(states[indices], states.T, precision=jax.lax.Precision.HIGHEST)
    norms = jnp.linalg.norm(states, axis=1)
    denominator = norms[indices, None] * norms[None, :]
    return dots / jnp.where(denominator == 0, 1.0, denominator)


@jax.jit
def _project(row, head, indices, weights, count):
    """Accumulate global and conditional expected counts on one device in 128-row tiles."""
    block = min(128, row.shape[1])
    states = jnp.pad(row[0], ((0, (-row.shape[1]) % block), (0, 0)))
    padded = jnp.pad(weights, ((0, 0), (0, states.shape[0] - weights.shape[1])))

    def accumulate(i, total):
        tile = jax.lax.dynamic_slice_in_dim(states, i * block, block, axis=0)
        coeff = jax.lax.dynamic_slice_in_dim(padded, i * block, block, axis=1)
        logits = jnp.matmul(tile, head, preferred_element_type=jnp.float32)
        probabilities = jnp.exp(jax.nn.log_softmax(logits, axis=1))
        return total + jnp.matmul(coeff, probabilities, precision=jax.lax.Precision.HIGHEST)

    initial = jnp.zeros((len(weights), head.shape[1]), dtype=jnp.float32)
    expected = jax.lax.fori_loop(0, (count + block - 1) // block, accumulate, initial)
    logits = jnp.matmul(row[0, indices], head, preferred_element_type=jnp.float32)
    return expected, logits


def _distributions(logits, expected, weights, successors):
    """Return full-vocabulary FP64 log probabilities for native and all corrected distributions."""
    observed = np.stack([np.bincount(successors, weights=w, minlength=logits.shape[1]) for w in weights])
    biases = np.log((observed + SMOOTHING) / (expected + SMOOTHING))
    corrected = [log_softmax(logits + a * biases[0] + b * biases[1:], axis=1) for a, b in ARMS.values()]
    return log_softmax(logits, axis=1), np.stack(corrected, axis=-1)


def _reference_errors(reference, labels, logps, changes):
    native, corrected = reference
    ix = np.arange(len(labels)), labels
    native_error = _max_error(native[ix], logps)
    expected = (native[ix][:, None] - corrected[ix]) / LN2
    errors = {name: _max_error(changes[..., i], expected[:, i]) for i, name in enumerate(ARMS)}
    return dict(
        max_native_logp_error=native_error,
        max_delta_error_bits=errors,
        ok=native_error <= LOGP_TOL and max(errors.values()) <= EFFECT_TOL_BITS,
    )


def _boundary(row, head, tokens, p, guard, temperature, observed, weights, expected, logits):
    """Separate histogram inclusion from the effect of changing a token on the model's query.

    Match the query and the first excluded key to the last included key so a one-token
    indexing error has substantial weight even at high similarity scales.
    """
    bank = p - guard
    key = row[0, bank - 1]
    fixed = row.at[0, p].set(key).at[0, bank].set(key)
    vocab = head.shape[1]
    freq = np.bincount(observed, minlength=vocab)
    freq[tokens[bank : bank + 2]] = bank + 1
    sentinel = int(freq.argmin())
    query = np.array([[p]], dtype=np.int32)
    target = np.array([[sentinel]], dtype=np.int32)
    results = {}
    for name, index in (("base", None), ("last_included", bank), ("first_excluded", bank + 1)):
        edited = tokens.copy()
        if index is not None:
            edited[index] = sentinel
        change = _fixed_changes(fixed, edited[None], query, target, head, guard, temperature)
        results[name] = np.asarray(change, dtype=np.float64)[0, 0] / LN2
    # Use the independently computed matching query for the included successor's expected shift.
    replaced = observed.copy()
    replaced[-1] = sentinel
    refs = [_distributions(logits, expected, weights, history)[1][0, sentinel] for history in (observed, replaced)]
    included = results["last_included"] - results["base"]
    excluded = _max_error(results["first_excluded"], results["base"])
    error = _max_error(included, (refs[0] - refs[1]) / LN2)
    signal = float(abs(included[list(ARMS).index("conditional_05")]))
    return dict(
        conditional_shift_bits=signal,
        max_included_error_bits=error,
        max_excluded_shift_bits=excluded,
        ok=signal > EFFECT_TOL_BITS and max(error, excluded) <= EFFECT_TOL_BITS,
    )


def _reference(scorer, inputs, probes, guard, temperature):
    """Transfer only a few cosine, count and output rows. Normalize and count observed IDs on the host."""
    tokens, positions = inputs[0][0], inputs[1][0]
    p = int(positions[0])
    bank = p - guard
    with jax.set_mesh(scorer.mesh):
        _, hidden = _scores_and_states(scorer.scoring_model, *scorer._inputs(*inputs))
        row = hidden.addressable_data(0)
        head = jax.sharding.reshard(scorer.model.output_proj, P()).addressable_data(0)
    if row.shape != (1, len(tokens), head.shape[0]) or row.dtype != jnp.bfloat16:
        raise ValueError("Expected one local BF16 document")
    # Add one diagnostic query matching the final eligible key for the boundary controls.
    indices = np.append(positions[probes], np.int32(bank - 1))
    cosine = _cosines(row, indices)
    probabilities = softmax(temperature * np.asarray(cosine, np.float64)[:, :bank], axis=1)
    ess = 1.0 / np.sum(probabilities**2, axis=1)
    weights = np.vstack((np.ones(bank), probabilities * ess[:, None]))
    projected, selected = _project(row, head, indices, weights.astype(np.float32), bank)
    expected, logits = np.asarray(projected, np.float64), np.asarray(selected, np.float64)
    if not np.isfinite(expected).all() or (expected < 0).any():
        raise ValueError("Invalid independent expected counts")
    mass_error = _max_error(expected.sum(axis=1) / weights.sum(axis=1), 1)
    observed = tokens[1 : bank + 1]
    boundary = _boundary(
        row, head, tokens, p, guard, temperature, observed, weights[[0, -1]], expected[[0, -1]], logits[-1:]
    )
    reference = _distributions(logits[:-1], expected[:-1], weights[:-1], observed)
    checks = dict(
        predictors=len(probes),
        projected_bytes=cosine.nbytes + projected.nbytes + selected.nbytes,
        max_relative_mass_error=mass_error,
        boundary=boundary,
        ok=mass_error <= MASS_TOL and boundary["ok"],
    )
    return reference, checks


def _predict(scorer, inputs, n, guard, temperature):
    logps, changes = predict(scorer, *inputs, guard=guard, temperature=temperature)
    if logps.shape != inputs[1].shape or not np.isfinite(logps).all() or logps.max() > 1e-4:
        raise ValueError("Invalid native predictions")
    if changes.shape != (*logps.shape, len(ARMS)) or not np.isfinite(changes).all() or changes[:, n:].any():
        raise ValueError("Invalid conditional changes or nonzero right padding")
    return logps[:, :n].astype(np.float64), changes[:, :n]


def check_conditional(
    scorer: NativeScorer,
    tokens: np.ndarray,
    positions: np.ndarray,
    targets: np.ndarray,
    n: int,
    *,
    guard: int = GUARD,
    temperature: float = TEMPERATURE,
) -> dict:
    """Test every unchanged prefix prediction, including its first changed successor as the original label."""
    p = int(positions[0])
    if n < 5 or not 0 <= guard < p or not np.array_equal(positions[:n], p + np.arange(n)):
        raise ValueError("Expected a nonempty bank and at least five successive predictions")
    if p + n > len(tokens) or not np.array_equal(tokens[p + 1 : p + n], targets[: n - 1]):
        raise ValueError("Expected a teacher-forced continuation")
    devices = scorer.mesh.size
    inputs = tuple(np.tile(a, (devices, 1)) for a in (tokens, positions, targets))
    scorer.score(*inputs)  # Warm the native executable before timing the same shape.
    start = time.monotonic()
    native = scorer.score(*inputs)
    native_time = time.monotonic() - start
    logps, delta = _predict(scorer, inputs, n, guard, temperature)
    native_error = _max_error(native[:, :n], logps)
    cuts = [int(x) for x in np.linspace(0, n - 2, 4, dtype=int)]
    probes = np.unique(np.r_[cuts, np.linspace(0, n - 1, 5, dtype=int)])
    ref, numerical = _reference(scorer, inputs, probes, guard, temperature)
    baseline = _reference_errors(ref, targets[probes], logps[:, probes], delta[:, probes])
    rng = np.random.default_rng(169)
    vocab = scorer.model.config.vocab_size
    checks, times = [], []
    # In the final row, change labels alone. Its full distribution must still be the original one.
    for cases in batched([*cuts, None], devices):
        altered, indices, labels = (a.copy() for a in inputs)
        for row, cut in enumerate(cases):
            span = labels[row, :n] if cut is None else altered[row, p + cut + 1 : p + n]
            span[:] = (span + rng.integers(1, vocab, size=len(span))) % vocab
        start = time.monotonic()
        after, change = _predict(scorer, (altered, indices, labels), n, guard, temperature)
        times.append(time.monotonic() - start)
        for row, cut in enumerate(cases):
            if cut is None:
                label_check = _reference_errors(ref, labels[row, probes], after[row, probes], change[row, probes])
                checks.append(dict(kind="labels", **label_check))
                continue
            prefix = slice(0, cut + 1)
            diff = after[row, prefix] - logps[row, prefix]
            effect = change[row, prefix] - delta[row, prefix]
            raw = _max_error(diff, 0)
            corrected = _max_error(diff[:, None] - LN2 * effect, 0)
            error = _max_error(effect, 0)
            checks.append(
                dict(
                    kind="suffix",
                    predictors=cut + 1,
                    max_native_logp_diff=raw,
                    max_corrected_logp_diff=corrected,
                    max_delta_diff_bits=error,
                    ok=max(raw, corrected) <= LOGP_TOL and error <= EFFECT_TOL_BITS,
                )
            )
    return dict(
        width=len(tokens),
        prompt=p + 1,
        targets=n,
        bank=p - guard,
        native_batch_seconds=native_time,
        median_conditional_batch_seconds=float(np.median(times)),
        max_native_logp_diff=native_error,
        numerical=numerical,
        baseline=baseline,
        checks=checks,
        ok=native_error <= LOGP_TOL and numerical["ok"] and baseline["ok"] and all(c["ok"] for c in checks),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_controls(parser)
    args = parse_args(parser=parser)
    if args.stage == "qwen" or args.context_scales or args.continuous_cache or args.token_losses:
        raise ValueError("Use native scoring without other logit interventions")
    if (
        args.conditions not in (None, ["full"])
        or set(args.sources or SOURCES) != set(SOURCES)
        or args.per_source not in (0, 1)
    ):
        raise ValueError("Audit one full book and one code document")
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    digest, examples = read_examples(args.corpus, 1, list(SOURCES))
    scorer, config, devices = load_scorer(args)
    groups = grouped_trials(scorer.tokenizer, examples, ["full"])
    reports = {}
    for trials in groups.values():
        for trial in trials:
            if trial.shape[0] != WIDTH or trial.max_visible_keys < 63 * 1024:
                raise ValueError("Expected a full-length document from the 65K panel")
            tokens, positions, targets = pack((trial,), 1)
            report = check_conditional(
                scorer,
                tokens[0],
                positions[0],
                targets[0],
                len(trial.target_ids),
                guard=args.history_guard,
                temperature=args.similarity_scale,
            )
            source = trial.example.source
            reports[source] = dict(
                report,
                source=source,
                dataset_hash=digest,
                tokenizer_revision=TOKENIZER_REVISION,
                size=args.size,
                stage=args.stage,
                checkpoint=scorer.checkpoint,
                devices=devices,
                device_kind=jax.devices()[0].device_kind,
                qk=config.qk_mult,
                log_scaling_n_floor=config.log_scaling_n_floor,
                log_scaling_alpha=config.log_scaling_alpha,
                log_scaling_power=config.log_scaling_power,
                uniform_ramp=args.uniform_ramp,
                depth_ramp=args.depth_ramp,
                adapter_sha256=args.adapter_sha256,
                guard=args.history_guard,
                temperature=args.similarity_scale,
                smoothing=SMOOTHING,
                arms=ARMS,
                tolerances=dict(logp=LOGP_TOL, relative_mass=MASS_TOL, effects_bits=EFFECT_TOL_BITS),
            )
    with fs.open(key, "wt") as output:
        for report in reports.values():
            output.write(json.dumps(report, allow_nan=False) + "\n")
    if set(reports) != set(SOURCES) or not all(r["ok"] for r in reports.values()):
        raise ValueError("Conditional audit failed. Inspect the aggregate errors in the report.")


if __name__ == "__main__":
    main()
