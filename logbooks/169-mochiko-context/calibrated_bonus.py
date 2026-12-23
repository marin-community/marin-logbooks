# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train and measure a calibrated distant-token correction on frozen 65K models.

Use the same train/score inputs as sparse_bonus, with exactly 512 predictions
at the end of each intact training row. Outputs are PREFIX-{native,control,
contrast,calibrated_control,calibrated}.jsonl. --policy includes conditional
arms, each calibrated after its own frozen correction.
"""

import argparse
import hashlib
import io
import json
import math
from dataclasses import asdict
from itertools import batched

import jax
import numpy as np
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LogScaling

from . import conditional_bias, sparse_bonus
from .analysis import NATURAL
from .bonus_calibration import FEATURES, OFFSET, QUERIES, VARIANTS, Gate, combine, extract, fit
from .bonus_features import GUARD
from .bonus_model import BATCH, EPOCHS, RATE, SEED, Params, initial, predictions
from .conditional_report import TEMPERATURE
from .fit_adapter import read_rows
from .history_ensemble import CAPS
from .measure import _record, grouped_trials, pack, read_examples
from .native import TOKENIZER_REVISION, NativeScorer
from .pool_audit import panel_anchors
from .sparse_bonus import SEQUENCE, _identity, save_head

RECIPE = dict(**sparse_bonus.RECIPE, calibration="recent-odds-trigram-v1", offset=OFFSET, queries=QUERIES)


def load(blob: bytes, digest: str) -> tuple[Params, Gate, dict]:
    """Verify the full head and gate archive before restoring its checkpoint."""
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("Calibrated head archive changed")
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        params = Params(*(data[name] for name in Params._fields))
    if meta["recipe"] != RECIPE or meta["model"]["tokenizer_revision"] != TOKENIZER_REVISION:
        raise ValueError("Incompatible calibration or tokenizer")
    for array, expected in zip(params, initial(FEATURES), strict=True):
        if array.dtype != np.float32 or array.shape != expected.shape or not np.isfinite(array).all():
            raise ValueError("Invalid calibrated parameters")
    saved = meta["gate"]
    gate = Gate(saved["cutoff"], tuple(saved["low"]), tuple(saved["high"]))
    if len(gate.low) != 2 or len(gate.high) != 2 or not all(0 <= x <= 1 for x in (gate.cutoff, *gate.low, *gate.high)):
        raise ValueError("Invalid calibration coefficients")
    return params, gate, meta


def training_rows(scorer, tokens):
    """Extract a causal tail from each intact training document, padding only the last device batch."""
    size = scorer.mesh.size
    chunks = []
    for i in range(0, len(tokens), size):
        ids = np.pad(tokens[i : i + size], ((0, max(0, i + size - len(tokens))), (0, 0)))
        positions = np.broadcast_to(np.arange(SEQUENCE - QUERIES - 1, SEQUENCE - 1, dtype=np.int32), (size, QUERIES))
        native, evidence, _, repetition = extract(scorer, ids, positions, ids[:, -QUERIES:])
        chunks.append((native, evidence, repetition))
        if i % 32 == 0:
            print("training rows", min(i + size, len(tokens)), flush=True)
    return jax.tree.map(lambda *values: np.concatenate(values)[: len(tokens)], *chunks)


def _train(args):
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    tokens, weights = read_rows(args.rows, args.sha256)
    if tokens.shape != weights.shape or tokens.ndim != 2 or tokens.shape[1] != SEQUENCE or tokens.dtype != np.int32:
        raise ValueError("Use 65,536-token rows from adapter_rows")
    scale = None
    if args.log_scale:
        floor, alpha, power = args.log_scale
        if not floor.is_integer() or not all(math.isfinite(v) and v > 0 for v in args.log_scale):
            raise ValueError("Use a positive integer log floor and finite positive scaling")
        scale = LogScaling(int(floor), alpha, power)
    scorer = NativeScorer(args.size, "ctx65k", args.checkpoint, qk_mult=args.qk, log_scale=scale)
    if tokens.min() < 0 or tokens.max() >= scorer.model.config.vocab_size:
        raise ValueError("Unexpected training token ID")
    weights = weights[:, -QUERIES - 1 : -1]
    indices = np.flatnonzero(np.all(np.isfinite(weights) & (weights > 0), axis=1))
    print("fully supervised tails", len(indices), "of", len(tokens), flush=True)
    anchors_hash = None
    if args.exclude:
        anchors = panel_anchors(scorer.tokenizer, args.exclude)
        anchors_hash = hashlib.sha256(b"".join(sorted(anchors.spans))).hexdigest()
        indices = indices[[not anchors.matches(tokens[i]) for i in indices]]
        print("after overlap screen", len(indices), flush=True)
    rows = len(indices) if args.max_rows is None else args.max_rows
    if not 8 <= rows <= len(indices):
        raise ValueError("Need at least eight eligible intact rows, up to the available count")
    indices = indices[:rows]
    native, evidence, repetition = training_rows(scorer, tokens[indices])
    params, gate, report = fit(native, evidence, repetition, weights[indices])
    metadata = dict(
        recipe=RECIPE,
        model=_identity(scorer, args.size, args.qk),
        gate=asdict(gate),
        rows_sha256=args.sha256,
        exclusion_anchors_sha256=anchors_hash,
        row_indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
        rows=rows,
        train_rows=rows - 2 * (rows // 8),
        calibration_rows=rows // 8,
        diagnostic_rows=rows // 8,
        seed=SEED,
        optimizer="adam",
        rate=RATE,
        batch=BATCH,
        epochs=EPOCHS,
    )
    blob = save_head(params, metadata)
    digest = hashlib.sha256(blob).hexdigest()
    load(blob, digest)
    print(json.dumps(dict(head_sha256=digest, diagnostic=report, **metadata), allow_nan=False), flush=True)
    fs.pipe_file(key, blob)


def predict(scorer, params, gate, inputs, *, policy):
    """Return log probabilities and conditional loss changes in bits for five matched variants."""
    if inputs[1].max() <= GUARD:
        logps, changes = sparse_bonus._batch(scorer, params, inputs, policy)
        delta = None if changes is None else np.repeat(changes[:, :, :1], len(VARIANTS), axis=2)
        return np.repeat(logps[:, :, :1], len(VARIANTS), axis=2), delta
    native, evidence, correction, repetition = extract(scorer, *inputs, policy=policy)
    logps, changes = combine(gate, repetition, *predictions(params, native, evidence, correction))
    return logps, None if changes is None else changes / math.log(2)


def _score(args):
    fs, key = filesystem_for(args.out)
    for name in VARIANTS:
        if fs.exists(f"{key}-{name}.jsonl"):
            raise FileExistsError(f"{args.out}-{name}.jsonl")
    store, path = filesystem_for(args.head)
    params, gate, metadata = load(store.cat_file(path), args.sha256)
    model = metadata["model"]
    scale = None
    if model["log_scaling_n_floor"] is not None:
        scale = LogScaling(model["log_scaling_n_floor"], model["log_scaling_alpha"], model["log_scaling_power"])
    digest, examples = read_examples(args.corpus, args.per_source, args.sources)
    if any(set(args.conditions) - ex.prompts.keys() for ex in examples):
        raise ValueError("Each example must provide every requested prompt")
    scorer = NativeScorer(model["size"], "ctx65k", model["checkpoint"], qk_mult=model["qk"], log_scale=scale)
    if _identity(scorer, model["size"], model["qk"]) != model:
        raise ValueError("Mismatched checkpoint or attention settings")
    results = {name: [] for name in VARIANTS}
    groups = grouped_trials(scorer.tokenizer, examples, args.conditions)
    for (width, count), trials in sorted(groups.items()):
        if width > SEQUENCE or count > QUERIES:
            raise ValueError("Use 65K panels with at most 512 target tokens")
        if any(t.condition in ("4k", "8k", "16k") and t.max_visible_keys > GUARD for t in trials):
            raise ValueError("Short controls must stay inside the protected window")
        batch = max(1, args.batch_tokens // width) * scorer.mesh.size
        print("scoring", len(trials), width, batch, flush=True)
        for chunk in batched(trials, batch):
            logps, delta = predict(scorer, params, gate, pack(chunk, batch), policy=args.policy)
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
                    calibration_variant=name,
                    calibration_sha256=args.sha256,
                    sparse_guard=GUARD,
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
    train.add_argument("--sha256", required=True, help="Digest of the verified adapter_rows archive")
    train.add_argument("--exclude", nargs="+", help="Extra evaluation panels for 64-token anchor screening")
    train.add_argument("--max-rows", type=int)
    train.add_argument("--out", required=True)
    evaluate = commands.add_parser("score")
    evaluate.set_defaults(run=_score)
    evaluate.add_argument("--head", required=True)
    evaluate.add_argument("--sha256", required=True, help="Digest of fitted archive")
    evaluate.add_argument("--corpus", required=True)
    evaluate.add_argument("--sources", nargs="+", choices=NATURAL, default=["book", "code"])
    evaluate.add_argument("--conditions", nargs="+", choices=CAPS, default=["4k", "16k", "32k", "full"])
    evaluate.add_argument("--per-source", type=int, default=0)
    evaluate.add_argument("--batch-tokens", type=int, default=16_384)
    evaluate.add_argument("--policy", action="store_true")
    evaluate.add_argument("--out", required=True, help="Output path prefix for all five score files")
    args = parser.parse_args()
    configure_coreweave_s3()
    args.run(args)


if __name__ == "__main__":
    main()
