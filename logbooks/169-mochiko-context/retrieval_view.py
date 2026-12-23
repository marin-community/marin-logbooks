# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reread distant blocks before the frozen 4K history for 65K book/code trials.

Score three additional 8K views. Supply --native-scores from measure
--token-losses to reuse the 4K and full passes. The output always includes
those native controls so history_ensemble --caps 4k full works directly.
Use retrieval_ensemble to compare the third view against matched controls.
"""

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import fields, replace

import numpy as np
from rigging.filesystem.buckets import filesystem_for

from .analysis import Key, Score, attention_settings
from .corpus import SEED, TOKENIZER_REVISION, Example, encode
from .measure import Trial, grouped_trials, load_scorer, measure, parse_args, read_examples
from .prefix_swap import _hash

NATIVE = ("4k", "full")
EXPERTS = ("bm25", "random", "contiguous")
BLOCK = 512
COUNT = 8
QUERY = 256
K1 = 1.2


def block_starts(prefix: list[int], query: list[int], *, source: str, uid: str) -> dict[str, list[int]]:
    """Select equal-width blocks before the recent history, using a binary BM25 query.

    Right-align the pool to make the last eight blocks an exact contiguous
    control. Equal document lengths cancel the BM25 length normalization.
    Prefer more recent blocks for ties and reread in original document order.
    """
    if len(query) != QUERY or len(prefix) < COUNT * BLOCK:
        raise ValueError("Need a complete query and at least eight older blocks")
    starts = list(range(len(prefix) % BLOCK, len(prefix), BLOCK))
    counts = [Counter(prefix[i : i + BLOCK]) for i in starts]
    terms = sorted(set(query))
    tf = np.asarray([[counts_i[term] for term in terms] for counts_i in counts])
    df = np.count_nonzero(tf, axis=0)
    idf = np.log((len(counts) + 1) / (df + 0.5))
    scores = np.sum(idf * (K1 + 1) * tf / (tf + K1), axis=1)
    ranked = sorted(range(len(starts)), key=lambda i: (scores[i], i), reverse=True)
    rng = random.Random(f"retrieval/{SEED}/{source}/{uid}")
    return {
        "bm25": sorted(starts[i] for i in ranked[:COUNT]),
        "random": sorted(rng.sample(starts, COUNT)),
        "contiguous": starts[-COUNT:],
    }


def reread(tokenizer, short: Trial, full: Trial) -> list[tuple[Trial, dict]]:
    """Keep the exact short prompt IDs and concatenate selected token spans without separators."""
    ex = full.example
    recent, history = ex.prompts["4k"], ex.prompts["full"]
    if full.shape[0] != 65536 or not history.endswith(recent) or short.target_ids != full.target_ids:
        raise ValueError(f"Expected paired 4K/65K histories of the same continuation for {ex.uid}")
    # Tokenize the text to the left of the frozen boundary separately. A BPE
    # token crossing that boundary must never enter both prefix and suffix.
    distant = history[: -len(recent)]
    prefix = encode(tokenizer, distant)
    if tokenizer.decode(prefix, clean_up_tokenization_spaces=False) != distant:
        raise ValueError(f"Non-reversible prefix for {ex.uid}")
    query = short.prompt_ids[-QUERY:]
    if query != full.prompt_ids[-QUERY:]:
        raise ValueError(f"Different prompt queries for {ex.uid}")
    starts = block_starts(prefix, query, source=ex.source, uid=ex.uid)
    views = []
    for name, offsets in starts.items():
        selected = [token for start in offsets for token in prefix[start : start + BLOCK]]
        ids = selected + short.prompt_ids
        # Decode only for the conventional text hash. Token IDs are authoritative
        # because a cut can split a Unicode scalar or expose a new BPE merge.
        rendered = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        trial = Trial(replace(ex, prompts={name: rendered}), name, ids, full.target_ids)
        if len(ids) + len(full.target_ids) > 8192:
            raise ValueError(f"Frozen prompt and complete target exceed 8K for {ex.uid}")
        selection = dict(
            block_tokens=BLOCK,
            query_tokens=QUERY,
            prefix_tokens=len(prefix),
            starts=offsets,
            prompt_ids_sha256=hashlib.sha256(np.asarray(ids, dtype="<i4")).hexdigest(),
            short_hash=_hash(recent),
            full_hash=_hash(history),
        )
        views.append((trial, selection))
    return views


def trials(tokenizer, examples: list[Example]):
    """Build native and reread batches with one shared target tokenization per document."""
    native = grouped_trials(tokenizer, examples, list(NATIVE))
    index = {(t.example.source, t.example.uid, t.condition): t for rows in native.values() for t in rows}
    if len(index) != 2 * len(examples):
        raise ValueError("Need distinct documents with both 4K and full histories")
    extra = defaultdict(list)
    selections = {}
    for ex in examples:
        short, full = (index[ex.source, ex.uid, name] for name in NATIVE)
        for trial, info in reread(tokenizer, short, full):
            extra[trial.shape].append(trial)
            selections[ex.source, ex.uid, trial.condition] = info
    return native, extra, selections


def native_rows(path: str, native, metadata: dict) -> list[dict]:
    """Reuse only native per-token scores from exactly matching input and model settings."""
    wanted: dict[Key, Trial] = {
        (t.example.source, t.example.uid, t.condition): t for rows in native.values() for t in rows
    }
    results = {}
    fs, key = filesystem_for(path)
    with fs.open(key, "rt") as stream:
        for row in map(json.loads, stream):
            identity = row["source"], row["uid"], row["condition"]
            if identity not in wanted:
                continue
            trial = wanted[identity]
            ex = trial.example
            if (
                identity in results
                or any(row[k] != metadata[k] for k in ("checkpoint", "size", "dataset_hash"))
                or attention_settings(row) != attention_settings(metadata)
                or row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION
                or row["prompt_hash"] != _hash(ex.prompts[trial.condition])
                or row["target_hash"] != _hash(ex.target)
                or row["prompt_tokens"] != len(trial.prompt_ids)
                or row["n_tokens"] != len(trial.target_ids)
                or row["n_bytes"] != len(ex.target.encode())
            ):
                raise ValueError(f"Duplicate or mismatched native score for {identity}")
            values = np.asarray(row.get("token_bits"), dtype=np.float64)
            if (
                values.shape != (len(trial.target_ids),)
                or not np.isfinite(values).all()
                or values.min() < -1e-6
                or not math.isclose(values.sum(), row["bits"], rel_tol=1e-10, abs_tol=1e-8)
            ):
                raise ValueError(f"Need consistent native --token-losses for {identity}")
            record = {field.name: row[field.name] for field in fields(Score)}
            record.update(prompt_tokens=len(trial.prompt_ids), first_bits=float(values[0]), token_bits=values.tolist())
            results[identity] = record
    if missing := wanted.keys() - results.keys():
        raise ValueError(f"Missing native scores including {min(missing)}")
    return list(results.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-scores", help="Optional matching 4K/full token losses to avoid rescoring both views.")
    args = parse_args(parser=parser)
    sources = args.sources or ["book", "code"]
    if set(sources) - {"book", "code"} or set(args.conditions or NATIVE) != set(NATIVE):
        parser.error("Use book and/or code with --conditions 4k full")
    if args.stage == "qwen" or args.continuous_cache or args.context_scales:
        parser.error("Use a native checkpoint without cache or interpolation")
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    digest, examples = read_examples(args.corpus, args.per_source, sources)
    scorer, config, devices = load_scorer(args)
    metadata = dict(
        dataset_hash=digest,
        checkpoint=scorer.checkpoint,
        size=args.size,
        stage=args.stage,
        tokenizer_revision=TOKENIZER_REVISION,
        qk=args.qk,
        depth_ramp=args.depth_ramp,
        uniform_ramp=args.uniform_ramp,
        adapter_sha256=args.adapter_sha256,
        log_scaling_n_floor=config.log_scaling_n_floor,
        log_scaling_alpha=config.log_scaling_alpha,
        log_scaling_power=config.log_scaling_power,
    )
    native, extra, selections = trials(scorer.tokenizer, examples)
    if args.native_scores:
        rows = native_rows(args.native_scores, native, metadata)
    else:
        rows = measure(scorer, native, args.batch_tokens, num_devices=devices, token_losses=True)
    for row in measure(scorer, extra, args.batch_tokens, num_devices=devices, token_losses=True):
        row["retrieval"] = selections[row["source"], row["uid"], row["condition"]]
        rows.append(row)
    with fs.open(key, "wt") as output:
        for row in rows:
            output.write(json.dumps({**row, **metadata}, allow_nan=False) + "\n")
    print("wrote", len(rows), args.out, flush=True)


if __name__ == "__main__":
    main()
