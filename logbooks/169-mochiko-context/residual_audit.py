# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check document-bias causality and numerical accuracy on one full book and one code document."""

import json
from itertools import batched

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from rigging.filesystem.buckets import filesystem_for
from scipy.special import log_softmax

from .cache_audit import LOGP_TOL, SOURCES, WIDTH
from .continuous_cache import _scores_and_states
from .measure import grouped_trials, load_scorer, pack, parse_args, read_examples
from .native import TOKENIZER_REVISION, NativeScorer
from .residual_bias import Predictions, effects, predict
from .residual_report import GUARD, SMOOTHING, STRENGTHS

BIAS_TOL = 3e-5
EFFECT_TOL_BITS = 1e-4
REFERENCE_ROWS = 8


@jax.jit
def _reference_projection(hidden, head, indices, count):
    """Recompute expectations on one device, using a separate blocking and normalization path."""
    states = hidden[0]
    block = min(128, len(states))

    def accumulate(i, total):
        start = block * i
        tile = jax.lax.dynamic_slice_in_dim(states, start, block, axis=0)
        logits = jnp.matmul(tile, head, preferred_element_type=jnp.float32)
        probabilities = jnp.exp(jax.nn.log_softmax(logits, axis=1))
        mask = jnp.arange(block) + start < count
        return total + jnp.sum(probabilities, where=mask[:, None], axis=0)

    expected = jax.lax.fori_loop(0, (count + block - 1) // block, accumulate, jnp.zeros(head.shape[1], jnp.float32))
    return expected, jnp.matmul(states[indices], head, preferred_element_type=jnp.float32)


def _max_error(a, b) -> float:
    value = float(np.max(np.abs(a - b)))
    if not np.isfinite(value):
        raise ValueError("Nonfinite audit error")
    return value


def _reference(scorer, inputs, counts, batch, changes, n):
    """Reconstruct the complete bias, then normalize a sample of full vocabularies in host FP64."""
    probes = np.linspace(0, n - 1, min(n, REFERENCE_ROWS), dtype=np.int32)
    with jax.set_mesh(scorer.mesh):
        _, hidden = _scores_and_states(scorer.scoring_model, *scorer._inputs(*inputs))
        row = hidden.addressable_data(0)
        head = jax.sharding.reshard(scorer.model.output_proj, P()).addressable_data(0)
    if row.shape != (1, inputs[0].shape[1], head.shape[0]) or row.dtype != jnp.bfloat16:
        raise ValueError("Expected one complete local BF16 document")
    count = int(counts.sum())
    projected, selected = _reference_projection(row, head, inputs[1][0, probes], count)
    expected, logits = np.asarray(projected, np.float64), np.asarray(selected, np.float64)
    bias = np.log((counts + SMOOTHING) / (expected + SMOOTHING))
    labels = inputs[2][0, probes]
    rows = np.arange(len(probes))
    logps = log_softmax(logits, axis=1)
    native = logps[rows, labels]
    slope = (np.exp(logps) @ bias - bias[labels]) / np.log(2)
    corrected = np.stack([log_softmax(logits + s * bias, axis=1)[rows, labels] for s in STRENGTHS], axis=1)
    reference = (native[:, None] - corrected) / np.log(2)
    mass_error = abs(float(expected.sum()) - count) / count
    bias_error = _max_error(batch.bias, bias)
    native_error = _max_error(batch.logps[:, probes], native)
    slope_error = _max_error(changes[:, probes, 0], slope)
    delta_error = _max_error(changes[:, probes, 1:], reference)
    return dict(
        predictors=len(probes),
        projected_bytes=projected.nbytes + selected.nbytes,
        relative_mass_error=mass_error,
        max_bias_error=bias_error,
        max_native_logp_error=native_error,
        max_slope_error_bits=slope_error,
        max_delta_error_bits=delta_error,
        ok=mass_error <= BIAS_TOL
        and bias_error <= BIAS_TOL
        and native_error <= LOGP_TOL
        and max(delta_error, slope_error) <= EFFECT_TOL_BITS,
    )


def _changes(scorer: NativeScorer, batch: Predictions, n: int) -> np.ndarray:
    if not np.isfinite(batch.logps).all() or not np.isfinite(batch.bias).all() or batch.logps.max() > 1e-4:
        raise ValueError("Invalid native scores or document biases")
    both = effects(scorer, batch, np.zeros_like(batch.bias))[:, :n]
    if both[:, :, 1].any():
        raise ValueError("Nonzero effect for the null bias")
    return both[:, :, 0]


def check_residual(
    scorer: NativeScorer, tokens: np.ndarray, positions: np.ndarray, targets: np.ndarray, n: int, *, guard: int = GUARD
) -> dict:
    """Perturb a native packed row, testing every retained prefix prediction at every strength."""
    p = int(positions[0])
    bank = p - guard
    if n < 5 or bank <= 0 or guard < 1 or not np.array_equal(positions[:n], p + np.arange(n)):
        raise ValueError("Expected a nonempty distant bank and at least five successive predictions")
    if p + n > len(tokens) or not np.array_equal(tokens[p + 1 : p + n], targets[: n - 1]):
        raise ValueError("The scoring inputs must contain the original teacher-forced continuation")
    vocab = scorer.model.config.vocab_size
    counts = np.bincount(tokens[1 : bank + 1], minlength=vocab)
    devices = scorer.mesh.size
    inputs = tuple(np.tile(a, (devices, 1)) for a in (tokens, positions, targets))
    base = predict(scorer, *inputs, guard=guard)
    changes = _changes(scorer, base, n)
    reference = _reference(scorer, inputs, counts, base, changes, n)
    # Test all input successors including the first scored token. Separately perturb the labels
    # to detect a scorer reading the answers even if none appear in the token input.
    probes = [("suffix", int(cut)) for cut in np.linspace(0, n - 2, 4, dtype=int)]
    probes += [("labels", 0), ("guard", 0), ("first_excluded", 0), ("last_included", 0)]
    checks = []
    rng = np.random.default_rng(169)
    for cases in batched(probes, devices):
        altered, indices, labels = (a.copy() for a in inputs)
        for row, (kind, cut) in enumerate(cases):
            if kind == "suffix":
                span = altered[row, p + cut + 1 : p + n]
            elif kind == "labels":
                span = labels[row, :n]
            elif kind == "guard":
                span = altered[row, bank + 1 : p + 1]
            elif kind == "first_excluded":
                span = altered[row, bank + 1 : bank + 2]
            else:
                span = altered[row, bank : bank + 1]
            span[:] = (span + rng.integers(1, vocab, size=len(span))) % vocab
        other = predict(scorer, altered, indices, labels, guard=guard)
        shifted = _changes(scorer, other, n)
        for row, (kind, cut) in enumerate(cases):
            # Changing the very last included successor only changes the observed histogram.
            # Every state used for the expected counts is strictly earlier.
            after = np.bincount(altered[row, 1 : bank + 1], minlength=vocab)
            expected = np.log((after + SMOOTHING) / (counts + SMOOTHING))
            observed = other.bias[row].astype(np.float64) - base.bias[row]
            error = _max_error(observed, expected)
            check = dict(
                kind=kind, max_bias_shift=float(np.abs(observed).max()), max_bias_error=error, ok=error <= BIAS_TOL
            )
            if kind == "last_included":
                check["ok"] &= check["max_bias_shift"] > BIAS_TOL
            if kind == "suffix":
                prefix = slice(0, cut + 1)
                diff = other.logps[row, prefix].astype(np.float64) - base.logps[row, prefix]
                effect_diff = shifted[row, prefix] - changes[row, prefix]
                corrected = diff[:, None] - np.log(2) * effect_diff[:, 1:]
                logp_error = _max_error(diff, 0)
                corrected_error = _max_error(corrected, 0)
                effect_error = _max_error(effect_diff, 0)
                check.update(
                    predictors=cut + 1,
                    max_native_logp_diff=logp_error,
                    max_corrected_logp_diff=corrected_error,
                    max_effect_diff_bits=effect_error,
                )
                check["ok"] &= max(logp_error, corrected_error) <= LOGP_TOL and effect_error <= EFFECT_TOL_BITS
            checks.append(check)
    return dict(
        ok=reference["ok"] and all(c["ok"] for c in checks),
        width=len(tokens),
        prompt=p + 1,
        targets=n,
        bank=bank,
        reference=reference,
        checks=checks,
    )


def main():
    args = parse_args()
    if args.stage == "qwen" or args.context_scales or args.token_losses or args.conditions not in (None, ["full"]):
        raise ValueError("Use native full-window scoring with unscaled logits")
    if set(args.sources or SOURCES) != set(SOURCES) or args.per_source not in (0, 1):
        raise ValueError("Audit one book and one code document")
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
            inputs = pack((trial,), 1)
            report = check_residual(scorer, *(a[0] for a in inputs), n=len(trial.target_ids))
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
                strengths=STRENGTHS,
                smoothing=SMOOTHING,
                guard=GUARD,
                tolerances=dict(logp=LOGP_TOL, bias=BIAS_TOL, effects_bits=EFFECT_TOL_BITS),
            )
    with fs.open(key, "wt") as output:
        for report in reports.values():
            output.write(json.dumps(report, allow_nan=False) + "\n")
    if set(reports) != set(SOURCES) or not all(r["ok"] for r in reports.values()):
        raise ValueError("Residual audit failed. Inspect the aggregate errors in the report.")


if __name__ == "__main__":
    main()
