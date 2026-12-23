# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit and score a sparse output correction on frozen 65K Mochiko checkpoints.

Train on adapter_rows' intact, overlap-screened archive. Score verifies the
resulting head archive and writes PREFIX-{native,learned,placebo,constant}.jsonl.
Use --policy for compatibility with policy_comparison and conditional_ensemble.
"""

import argparse
import hashlib
import io
import json
import math
from itertools import batched

import jax
import numpy as np
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LogScaling

from . import conditional_bias
from .analysis import NATURAL
from .bonus_features import GUARD, NEIGHBORS, RECENT, SUFFIX, Evidence, extract
from .bonus_model import BATCH, BOUND, EPOCHS, RATE, SEED, VARIANTS, Params, fit_head, initial, predictions
from .conditional_report import TEMPERATURE
from .fit_adapter import read_rows
from .history_ensemble import CAPS
from .measure import _record, grouped_trials, pack, read_examples
from .native import TOKENIZER_REVISION, NativeScorer
from .pool_audit import panel_anchors

SEQUENCE = 65_536
RECIPE = dict(version=1, guard=GUARD, neighbors=NEIGHBORS, suffix=SUFFIX, recent=RECENT, bound=BOUND)


def sample_positions(weights: np.ndarray, queries: int, *, guard: int = GUARD) -> tuple[np.ndarray, np.ndarray]:
    """Sample supervised predictors uniformly per row and correct for their inclusion probabilities."""
    if queries < 1 or not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError("Expected positive sample count and nonnegative finite weights")
    rng = np.random.default_rng(SEED)
    positions = np.empty((len(weights), queries), np.int32)
    sampled = np.empty_like(positions, dtype=np.float32)
    for i, row in enumerate(weights):
        valid = np.flatnonzero(row[guard + 1 : -1] > 0) + guard + 1
        if len(valid) < queries:
            raise ValueError(f"Only {len(valid)} eligible predictors in row {i}")
        positions[i] = np.sort(rng.choice(valid, queries, replace=False))
        sampled[i] = row[positions[i]] * (len(valid) / queries)
    return positions, sampled


def training_evidence(
    scorer: NativeScorer, tokens: np.ndarray, positions: np.ndarray, *, guard: int = GUARD
) -> Evidence:
    """Run each frozen training row once, retaining only the small candidate features and hit masks."""
    batch = scorer.mesh.size
    chunks = []
    for i in range(0, len(tokens), batch):
        pad = ((0, max(0, i + batch - len(tokens))), (0, 0))
        ids = np.pad(tokens[i : i + batch], pad)
        index = np.pad(positions[i : i + batch], pad)
        labels = np.take_along_axis(ids, index + 1, axis=1)
        native, evidence, _ = extract(scorer, ids, index, labels, guard=guard)
        if not np.isfinite(native).all() or not np.isfinite(evidence.features).all():
            raise ValueError("Nonfinite frozen model outputs")
        chunks.append(evidence)
        if i % 32 == 0:
            print("training rows", min(i + batch, len(tokens)), flush=True)
    return jax.tree.map(lambda *values: np.concatenate(values)[: len(tokens)], *chunks)


def save_head(params: Params, metadata: dict) -> bytes:
    with io.BytesIO() as data:
        np.savez(data, metadata=json.dumps(metadata, allow_nan=False), **params._asdict())
        return data.getvalue()


def load_head(blob: bytes, digest: str) -> tuple[Params, dict]:
    """Require the exact published archive and the same feature recipe."""
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("Sparse head archive changed")
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        params = Params(*(data[name] for name in Params._fields))
    if meta["recipe"] != RECIPE or meta["model"]["tokenizer_revision"] != TOKENIZER_REVISION:
        raise ValueError("Incompatible feature recipe or tokenizer")
    for array, expected in zip(params, initial(10), strict=True):
        if array.dtype != np.float32 or array.shape != expected.shape or not np.isfinite(array).all():
            raise ValueError("Invalid sparse head parameters")
    return params, meta


def _identity(scorer: NativeScorer, size: str, qk: float | None) -> dict:
    config = scorer.model.config
    return dict(
        size=size,
        stage="ctx65k",
        checkpoint=scorer.checkpoint,
        tokenizer_revision=TOKENIZER_REVISION,
        qk=qk,
        log_scaling_n_floor=config.log_scaling_n_floor,
        log_scaling_alpha=config.log_scaling_alpha,
        log_scaling_power=config.log_scaling_power,
    )


def _train(args):
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    tokens, weights = read_rows(args.rows, args.sha256)
    if tokens.shape != weights.shape or tokens.ndim != 2 or tokens.shape[1] != SEQUENCE or tokens.dtype != np.int32:
        raise ValueError("Use intact 65,536-token rows from adapter_rows")
    scale = None
    if args.log_scale:
        floor, alpha, power = args.log_scale
        if not floor.is_integer() or not all(math.isfinite(x) and x > 0 for x in args.log_scale):
            raise ValueError("Use a positive integer log floor and finite positive scaling")
        scale = LogScaling(int(floor), alpha, power)
    scorer = NativeScorer(args.size, "ctx65k", args.checkpoint, qk_mult=args.qk, log_scale=scale)
    if tokens.min() < 0 or tokens.max() >= scorer.model.config.vocab_size:
        raise ValueError("Unexpected training token ID")
    indices = np.arange(len(tokens))
    anchors_hash = None
    if args.exclude:
        anchors = panel_anchors(scorer.tokenizer, args.exclude)
        anchors_hash = hashlib.sha256(b"".join(sorted(anchors.spans))).hexdigest()
        indices = indices[[not anchors.matches(row) for row in tokens]]
        print("excluded", len(tokens) - len(indices), "of", len(tokens), flush=True)
    if args.max_rows is not None:
        if not 2 <= args.max_rows <= len(indices):
            raise ValueError("Requested more rows than available or too few for a split")
        indices = indices[: args.max_rows]
    if len(indices) < 2:
        raise ValueError("Need at least two rows after filtering")
    positions, sampled = sample_positions(weights[indices], args.queries)
    train_rows = len(indices) - max(1, len(indices) // 8)
    evidence = training_evidence(scorer, tokens[indices], positions)
    params, report = fit_head(evidence, sampled, train_rows=train_rows)
    metadata = dict(
        recipe=RECIPE,
        model=_identity(scorer, args.size, args.qk),
        rows_sha256=args.sha256,
        exclusion_anchors_sha256=anchors_hash,
        row_indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
        positions_sha256=hashlib.sha256(positions.tobytes()).hexdigest(),
        rows=len(indices),
        train_rows=train_rows,
        queries=args.queries,
        seed=SEED,
        optimizer="adam",
        rate=RATE,
        batch=BATCH,
        epochs=EPOCHS,
    )
    blob = save_head(params, metadata)
    digest = hashlib.sha256(blob).hexdigest()
    load_head(blob, digest)
    print(json.dumps(dict(head_sha256=digest, validation=report, **metadata), allow_nan=False), flush=True)
    fs.pipe_file(key, blob)


def _batch(scorer, params, inputs, policy):
    if inputs[1].max() <= GUARD:
        if policy:
            native, delta = conditional_bias.predict(scorer, *inputs, guard=0)
            return np.repeat(native[..., None], len(VARIANTS), axis=-1), np.repeat(
                delta[..., None, :], len(VARIANTS), axis=-2
            )
        return np.repeat(scorer.score(*inputs)[..., None], len(VARIANTS), axis=-1), None
    native, evidence, correction = extract(scorer, *inputs, policy=policy)
    logps, changes = predictions(params, native, evidence, correction)
    return logps, None if changes is None else changes / math.log(2)


def score(scorer, groups, params: Params, *, policy: bool, batch_tokens: int) -> dict[str, list[dict]]:
    """Produce paired rows from one native forward per batch, preserving short predictions exactly."""
    results = {name: [] for name in VARIANTS}
    for (width, _), trials in sorted(groups.items()):
        if width > SEQUENCE or any(t.condition in ("4k", "8k", "16k") and t.max_visible_keys > GUARD for t in trials):
            raise ValueError("Use a 65K panel with all short controls inside the protected window")
        batch = max(1, batch_tokens // width) * scorer.mesh.size
        print("scoring", len(trials), width, batch, flush=True)
        for chunk in batched(trials, batch):
            logps, delta = _batch(scorer, params, pack(chunk, batch), policy)
            if not np.isfinite(logps).all() or logps.max() > 1e-4:
                raise ValueError("Invalid model predictions")
            for i, trial in enumerate(chunk):
                for j, name in enumerate(VARIANTS):
                    if delta is None:
                        row = _record(trial, logps[i, :, j], None, token_losses=True)
                    else:
                        row = conditional_bias._conditional_record(
                            trial, logps[i, :, j], delta[i, :, j], guard=0, temperature=TEMPERATURE, token_losses=True
                        )
                    results[name].append(row)
    return results


def _score(args):
    fs, key = filesystem_for(args.out)
    for name in VARIANTS:
        if fs.exists(f"{key}-{name}.jsonl"):
            raise FileExistsError(f"{args.out}-{name}.jsonl")
    store, path = filesystem_for(args.head)
    params, meta = load_head(store.cat_file(path), args.sha256)
    model = meta["model"]
    scale = None
    if model["log_scaling_n_floor"] is not None:
        scale = LogScaling(model["log_scaling_n_floor"], model["log_scaling_alpha"], model["log_scaling_power"])
    digest, examples = read_examples(args.corpus, args.per_source, args.sources)
    if any(set(args.conditions) - ex.prompts.keys() for ex in examples):
        raise ValueError("Each example must provide every requested prompt")
    scorer = NativeScorer(model["size"], "ctx65k", model["checkpoint"], qk_mult=model["qk"], log_scale=scale)
    if _identity(scorer, model["size"], model["qk"]) != model:
        raise ValueError("Mismatched checkpoint or attention settings")
    groups = grouped_trials(scorer.tokenizer, examples, args.conditions)
    results = score(scorer, groups, params, policy=args.policy, batch_tokens=args.batch_tokens)
    for name, rows in results.items():
        adapter = None if name == "native" else hashlib.sha256(f"{args.sha256}/{name}".encode()).hexdigest()
        with fs.open(f"{key}-{name}.jsonl", "wt") as output:
            for row in rows:
                row.update(
                    **model,
                    dataset_hash=digest,
                    adapter_sha256=adapter,
                    sparse_variant=name,
                    sparse_head_sha256=args.sha256,
                    sparse_guard=GUARD,
                )
                output.write(json.dumps(row, allow_nan=False) + "\n")
        print("wrote", len(rows), name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    train = commands.add_parser("train", help="Fit three corrections on frozen, single-document training rows.")
    train.set_defaults(run=_train)
    train.add_argument("--size", required=True)
    train.add_argument("--checkpoint", required=True)
    train.add_argument("--qk", type=float)
    train.add_argument("--log-scale", nargs=3, type=float, metavar=("FLOOR", "ALPHA", "POWER"))
    train.add_argument("--rows", required=True, help="Verified adapter_rows archive")
    train.add_argument("--sha256", required=True, help="SHA-256 of the training-row archive")
    train.add_argument("--exclude", nargs="+", help="Extra panels for the 64-token anchor screen")
    train.add_argument("--max-rows", type=int, help="Optional limit after screening")
    train.add_argument("--queries", type=int, default=512, help="Sampled predictors per row")
    train.add_argument("--out", required=True, help="Head archive path")
    evaluate = commands.add_parser("score", help="Score the frozen native model and all three variants together.")
    evaluate.set_defaults(run=_score)
    evaluate.add_argument("--head", required=True)
    evaluate.add_argument("--sha256", required=True, help="SHA-256 of the fitted head archive")
    evaluate.add_argument("--corpus", required=True)
    evaluate.add_argument("--per-source", type=int, default=0)
    evaluate.add_argument("--sources", nargs="+", choices=NATURAL, default=["book", "code"])
    evaluate.add_argument("--conditions", nargs="+", choices=CAPS, default=["4k", "16k", "32k", "full"])
    evaluate.add_argument("--batch-tokens", type=int, default=16_384)
    evaluate.add_argument("--policy", action="store_true", help="Also score the six frozen conditional corrections")
    evaluate.add_argument("--out", required=True, help="Output prefix for four score files")
    args = parser.parse_args()
    configure_coreweave_s3()
    args.run(args)


if __name__ == "__main__":
    main()
