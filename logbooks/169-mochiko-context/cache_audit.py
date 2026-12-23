# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check native neural-cache causality and target probabilities on two full 65K documents."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from rigging.filesystem.buckets import filesystem_for

from .continuous_cache import _scores_and_states, cache_scores
from .measure import grouped_trials, load_scorer, pack, parse_args, read_examples
from .native import TOKENIZER_REVISION, NativeScorer

SOURCES = ("book", "code")
WIDTH = 65_536
TEMPERATURE = 32.0
GUARD = 0
LOGP_TOL = 1e-3
SUFFIX_MASS_TOL = 1e-5
REFERENCE_MASS_TOL = 2e-5
RELATIVE_TOL = 1e-4
MAX_STATE_BYTES = 512 * 1024**2


def reference_masses(hidden: np.ndarray, tokens: np.ndarray, positions: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute each full distribution on the CPU from the original BF16 vectors and observed successors."""
    states = hidden[: int(positions.max()) + 1].astype(np.float64)
    norms = np.sqrt(np.einsum("ij,ij->i", states, states))
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid hidden states for cosine similarity")
    states /= norms[:, None]
    # A small probe-by-history matrix keeps the CPU reference independent of the device's tiled reductions.
    cosines = states[positions] @ states.T
    probabilities = []
    for cosine, i, label in zip(cosines, positions, labels, strict=True):
        weights = np.exp(TEMPERATURE * cosine[:i])
        distribution = np.bincount(tokens[1 : i + 1], weights=weights / weights.sum(), minlength=int(label) + 1)
        if not abs(distribution.sum() - 1.0) < 1e-11:
            raise ValueError("Invalid reference distribution")
        probabilities.append(distribution[label])
    return np.asarray(probabilities)


def _one_document(scorer: NativeScorer, tokens: np.ndarray, positions: np.ndarray, labels: np.ndarray) -> np.ndarray:
    # The batch repeats one document across the mesh. Copy just one local row before converting to FP64.
    with jax.set_mesh(scorer.mesh):
        _, hidden = _scores_and_states(scorer.scoring_model, *scorer._inputs(tokens, positions, labels))
        row = hidden.addressable_data(0)
        expected = (1, tokens.shape[1], scorer.model.config.hidden_dim)
        if row.shape != expected or row.dtype != jnp.bfloat16 or row.nbytes > MAX_STATE_BYTES:
            raise ValueError(f"Expected one local BF16 document, got {row.shape} {row.dtype}")
        return np.asarray(row)[0]


def _scores(scorer: NativeScorer, tokens: np.ndarray, positions: np.ndarray, labels: np.ndarray):
    logps, masses = cache_scores(scorer, tokens, positions, labels, (TEMPERATURE,), (GUARD,))
    if logps.shape != labels.shape or not np.isfinite(logps).all() or logps.max() > 1e-4:
        raise ValueError("Invalid cache scorer log probabilities")
    if (
        masses.shape != (*labels.shape, 1, 1)
        or not np.isfinite(masses).all()
        or (masses < 0).any()
        or (masses > 1).any()
    ):
        raise ValueError("Invalid cache mass at a nonempty predictor")
    return logps, masses[:, :, 0, 0]


def _mass_errors(actual: np.ndarray, expected: np.ndarray) -> dict:
    error = np.abs(actual - expected)
    relative = error / np.where(expected > 0, expected, 1)
    return dict(
        max_abs=float(error.max()),
        max_relative=float(relative.max()),
        support_mismatches=int(np.count_nonzero((actual == 0) != (expected == 0))),
    )


def _within(errors: dict, tolerance: float) -> bool:
    return errors["max_abs"] <= tolerance and errors["max_relative"] <= RELATIVE_TOL and not errors["support_mismatches"]


def check_cache(scorer: NativeScorer, tokens: np.ndarray, valid: int, targets: np.ndarray) -> dict:
    """Audit a right-padded native row against independent FP64 masses and four changed suffixes.

    The first target uses the final prompt state. The last target is absent from the input.
    All probes use the original labels, including the first changed token at each cut.
    """
    width, first = len(tokens), valid - len(targets)
    if not width // 2 <= first < valid - 1 < width or not np.array_equal(tokens[first + 1 : valid], targets[:-1]):
        raise ValueError("Expected a full, teacher-forced row with multiple continuation tokens")
    cuts = [max(1, width // 16 - 1), width // 4 - 1, width // 2 - 1, first + (len(targets) - 1) // 2]
    # Include i=1, all four cuts, the start of the continuation and the final teacher-forced predictor.
    probes = [np.linspace(1, cut, 8, dtype=np.int32) for cut in cuts]
    probes.append(np.linspace(first, valid - 1, 16, dtype=np.int32))
    indices = np.unique(np.concatenate(probes))
    original = np.concatenate((tokens[1 : first + 1], targets))[indices]
    devices = scorer.mesh.size
    inputs, positions, labels = (np.tile(a, (devices, 1)) for a in (tokens, indices, original))
    logps, mass = _scores(scorer, inputs, positions, labels)
    native = scorer.score(inputs, positions, labels)
    if native.shape != logps.shape or not np.isfinite(native).all():
        raise ValueError("Invalid native log probabilities")
    native_error = float(np.max(np.abs(logps - native)))
    hidden = _one_document(scorer, inputs, positions, labels)
    expected = reference_masses(hidden, tokens, indices, original)
    reference = _mass_errors(mass, expected)
    continuation = indices >= first
    hits = int(np.count_nonzero(expected))
    continuation_hits = int(np.count_nonzero(expected[continuation]))

    checks = []
    rng = np.random.default_rng(169)
    for offset in range(0, len(cuts), devices):
        batch = cuts[offset : offset + devices]
        changed = inputs.copy()
        for row, cut in enumerate(batch):
            suffix = changed[row, cut + 1 : valid]
            # A nonzero shift guarantees a different immediate successor even for a repeated token.
            vocab = scorer.model.config.vocab_size
            suffix[:] = (suffix + rng.integers(1, vocab, size=len(suffix))) % vocab
        after_logps, after_mass = _scores(scorer, changed, positions, labels)
        for row, cut in enumerate(batch):
            prefix = indices <= cut
            error = float(np.max(np.abs(logps[row, prefix] - after_logps[row, prefix])))
            delta = _mass_errors(after_mass[row, prefix], mass[row, prefix])
            checks.append(
                dict(
                    keys=cut + 1,
                    changed=valid - cut - 1,
                    predictors=int(prefix.sum()),
                    max_logp_diff=error,
                    mass=delta,
                    ok=error <= LOGP_TOL and _within(delta, SUFFIX_MASS_TOL),
                )
            )
    return dict(
        width=width,
        valid=valid,
        continuation_tokens=len(targets),
        predictors=len(indices),
        continuation_predictors=int(continuation.sum()),
        hits=hits,
        continuation_hits=continuation_hits,
        hidden_bytes=hidden.nbytes,
        max_native_logp_diff=native_error,
        reference_mass=reference,
        cuts=checks,
        ok=hits >= len(cuts)
        and continuation_hits > 0
        and native_error <= LOGP_TOL
        and _within(reference, REFERENCE_MASS_TOL)
        and all(c["ok"] for c in checks),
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
    documents = {}
    for trials in groups.values():
        for trial in trials:
            if trial.shape[0] != WIDTH or trial.max_visible_keys < 63 * 1024:
                raise ValueError("Expected a full-length document from the 65K panel")
            tokens, _, labels = pack((trial,), 1)
            documents[trial.example.source] = check_cache(
                scorer, tokens[0], trial.max_visible_keys, labels[0, : len(trial.target_ids)]
            )
    report = dict(
        ok=set(documents) == set(SOURCES) and all(d["ok"] for d in documents.values()),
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
        temperature=TEMPERATURE,
        guard=GUARD,
        tolerances=dict(
            logp=LOGP_TOL, suffix_mass=SUFFIX_MASS_TOL, reference_mass=REFERENCE_MASS_TOL, relative=RELATIVE_TOL
        ),
        documents=documents,
    )
    with fs.open(key, "wt") as output:
        output.write(json.dumps(report, allow_nan=False) + "\n")
    if not report["ok"]:
        raise ValueError("Cache audit failed. Inspect the aggregate errors in the report.")


if __name__ == "__main__":
    main()
