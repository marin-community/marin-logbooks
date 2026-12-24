# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train and evaluate a gated within-document neural and lexical probability cache.

Use sparse_bonus's train/score arguments. The output prefix gets one .jsonl
file each for native, joint, constant, semantic, lexical and rotated. With
--policy the frozen conditional corrections apply to the native component.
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
from .bonus_features import GUARD, RECENT, SUFFIX
from .bonus_model import BATCH, EPOCHS, RATE, SEED
from .conditional_report import TEMPERATURE
from .fit_adapter import read_rows
from .gated_cache import (
    COSINE,
    MAX_WEIGHT,
    MIN_SUFFIX,
    NEIGHBORS,
    PRIOR_LOGIT,
    VARIANTS,
    Batch,
    Gate,
    extract,
    fit,
    initial,
    predictions,
)
from .history_ensemble import CAPS
from .measure import _record, grouped_trials, pack, read_examples
from .native import TOKENIZER_REVISION, NativeScorer
from .pool_audit import panel_anchors
from .sparse_bonus import SEQUENCE, _identity, sample_positions

RECIPE = dict(
    version="joint-v1",
    variants=list(VARIANTS),
    guard=GUARD,
    recent=RECENT,
    neighbors=NEIGHBORS,
    cosine=COSINE,
    min_suffix=MIN_SUFFIX,
    max_suffix=SUFFIX,
    prior_logit=PRIOR_LOGIT,
    max_weight=MAX_WEIGHT,
)


def archive(params: Gate, metadata: dict) -> bytes:
    with io.BytesIO() as data:
        np.savez(data, metadata=json.dumps(metadata, allow_nan=False), **params._asdict())
        return data.getvalue()


def restore(blob: bytes, digest: str) -> tuple[Gate, dict]:
    """Verify the entire trained gate and its cache and model settings."""
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("Gate archive changed")
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        gate = Gate(*(data[name] for name in Gate._fields))
    model = meta["model"]
    if meta["recipe"] != RECIPE or model["tokenizer_revision"] != TOKENIZER_REVISION or model["stage"] != "ctx65k":
        raise ValueError("Incompatible cache recipe, stage or tokenizer")
    for array, expected in zip(gate, initial(), strict=True):
        if array.dtype != np.float32 or array.shape != expected.shape or not np.isfinite(array).all():
            raise ValueError("Invalid gate parameters")
    return gate, model


def training_batch(scorer: NativeScorer, tokens: np.ndarray, positions: np.ndarray) -> Batch:
    """Use each training document once, right-padding the last device batch."""
    size = scorer.mesh.size
    chunks = []
    for i in range(0, len(tokens), size):
        pad = ((0, max(0, i + size - len(tokens))), (0, 0))
        ids = np.pad(tokens[i : i + size], pad)
        at = np.pad(positions[i : i + size], pad)
        data, _ = extract(scorer, ids, at, np.take_along_axis(ids, at + 1, axis=1))
        chunks.append(data)
        if i % 32 == 0:
            print("training rows", min(i + size, len(tokens)), flush=True)
    return jax.tree.map(lambda *x: np.concatenate(x)[: len(tokens)], *chunks)


def _train(args):
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    tokens, weights = read_rows(args.rows, args.sha256)
    if tokens.shape != weights.shape or tokens.ndim != 2 or tokens.shape[1] != SEQUENCE or tokens.dtype != np.int32:
        raise ValueError("Use the intact 65,536-token adapter_rows archive")
    scale = None
    if args.log_scale:
        floor, alpha, power = args.log_scale
        if not floor.is_integer() or not all(math.isfinite(x) and x > 0 for x in args.log_scale):
            raise ValueError("Use a positive integer log floor and finite positive scaling")
        scale = LogScaling(int(floor), alpha, power)
    scorer = NativeScorer(args.size, "ctx65k", args.checkpoint, qk_mult=args.qk, log_scale=scale)
    if tokens.min() < 0 or tokens.max() >= scorer.model.config.vocab_size:
        raise ValueError("Unexpected training token ID")
    anchors = panel_anchors(scorer.tokenizer, args.exclude)
    indices = np.flatnonzero([not anchors.matches(row) for row in tokens])
    print("after overlap screen", len(indices), "of", len(tokens), flush=True)
    rows = len(indices) if args.max_rows is None else args.max_rows
    if not 8 <= rows <= len(indices):
        raise ValueError("Use at least eight screened training rows, up to the available count")
    indices = indices[:rows]
    at, sampled = sample_positions(weights[indices], args.queries)
    split = rows - rows // 8
    params, report = fit(training_batch(scorer, tokens[indices], at), sampled, split)
    metadata = dict(
        recipe=RECIPE,
        model=_identity(scorer, args.size, args.qk),
        rows_sha256=args.sha256,
        exclusion_anchors_sha256=hashlib.sha256(b"".join(sorted(anchors.spans))).hexdigest(),
        row_indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
        positions_sha256=hashlib.sha256(at.tobytes()).hexdigest(),
        rows=rows,
        train_rows=split,
        queries=args.queries,
        seed=SEED,
        optimizer="adam",
        rate=RATE,
        batch=BATCH,
        epochs=EPOCHS,
    )
    blob = archive(params, metadata)
    digest = hashlib.sha256(blob).hexdigest()
    restore(blob, digest)
    print(json.dumps(dict(head_sha256=digest, diagnostic=report, **metadata), allow_nan=False), flush=True)
    fs.pipe_file(key, blob)


def predict(scorer, gate, inputs, *, policy):
    """Return log probabilities and optional conditional loss changes in bits in VARIANTS order."""
    if inputs[1].max() <= GUARD:
        if policy:
            native, changes = conditional_bias.predict(scorer, *inputs, guard=0)
            delta = np.repeat(changes[:, :, None], len(VARIANTS), axis=2)
        else:
            native, delta = scorer.score(*inputs), None
        return np.repeat(native[..., None], len(VARIANTS), axis=-1), delta
    data, correction = extract(scorer, *inputs, policy=policy)
    logps, changes = predictions(gate, data, correction)
    return logps, None if changes is None else changes / math.log(2)


def _score(args):
    fs, key = filesystem_for(args.out)
    for name in VARIANTS:
        if fs.exists(f"{key}-{name}.jsonl"):
            raise FileExistsError(f"{args.out}-{name}.jsonl")
    store, path = filesystem_for(args.head)
    gate, model = restore(store.cat_file(path), args.sha256)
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
    results = {name: [] for name in VARIANTS}
    for (width, _), trials in sorted(groups.items()):
        if width > SEQUENCE or any(t.condition in ("4k", "8k", "16k") and t.max_visible_keys > GUARD for t in trials):
            raise ValueError("Use 65K panels with short controls inside the protected window")
        batch = max(1, args.batch_tokens // width) * scorer.mesh.size
        print("scoring", len(trials), width, batch, flush=True)
        for chunk in batched(trials, batch):
            logps, delta = predict(scorer, gate, pack(chunk, batch), policy=args.policy)
            for i, trial in enumerate(chunk):
                for j, name in enumerate(VARIANTS):
                    if delta is None:
                        row = _record(trial, logps[i, :, j], None, token_losses=True)
                    else:
                        row = conditional_bias._conditional_record(
                            trial, logps[i, :, j], delta[i, :, j], guard=0, temperature=TEMPERATURE, token_losses=True
                        )
                    results[name].append(row)
    for name, rows in results.items():
        adapter = None if name == "native" else hashlib.sha256(f"{args.sha256}/{name}".encode()).hexdigest()
        with fs.open(f"{key}-{name}.jsonl", "wt") as output:
            for row in rows:
                row.update(
                    **model,
                    dataset_hash=digest,
                    adapter_sha256=adapter,
                    cache_variant=name,
                    cache_sha256=args.sha256,
                    cache_guard=GUARD,
                )
                output.write(json.dumps(row, allow_nan=False) + "\n")
        print("wrote", len(rows), name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    train = commands.add_parser("train")
    train.set_defaults(run=_train)
    train.add_argument("--size", required=True)
    train.add_argument("--checkpoint", required=True)
    train.add_argument("--qk", type=float)
    train.add_argument("--log-scale", nargs=3, type=float, metavar=("FLOOR", "ALPHA", "POWER"))
    train.add_argument("--rows", required=True)
    train.add_argument("--sha256", required=True, help="Digest of verified adapter_rows archive")
    train.add_argument("--exclude", nargs="+", required=True, help="Panels for additional 64-token anchor screening")
    train.add_argument("--max-rows", type=int)
    train.add_argument("--queries", type=int, default=512)
    train.add_argument("--out", required=True)
    evaluate = commands.add_parser("score")
    evaluate.set_defaults(run=_score)
    evaluate.add_argument("--head", required=True)
    evaluate.add_argument("--sha256", required=True, help="Digest of trained gate archive")
    evaluate.add_argument("--corpus", required=True)
    evaluate.add_argument("--sources", nargs="+", choices=NATURAL, default=["book", "code"])
    evaluate.add_argument("--conditions", nargs="+", choices=CAPS, default=["4k", "16k", "32k", "full"])
    evaluate.add_argument("--per-source", type=int, default=0)
    evaluate.add_argument("--batch-tokens", type=int, default=16_384)
    evaluate.add_argument("--policy", action="store_true")
    evaluate.add_argument("--out", required=True, help="Output path prefix for all six score files")
    args = parser.parse_args()
    configure_coreweave_s3()
    args.run(args)


if __name__ == "__main__":
    main()
