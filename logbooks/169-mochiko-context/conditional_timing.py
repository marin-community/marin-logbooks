# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Time warmed teacher-forced scoring of paired 4K and 65K or 262K rows on one host.

Reuse packed host inputs across methods. Each pass includes device transfers,
scoring, and CPU reductions. The conditional path computes all six corrections
in conditional_bias.predict, then mixes one fixed pair of corrected views.
First passes include execution and any compilation. No generation is timed.
"""

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from enum import StrEnum
from itertools import batched
from statistics import median

import jax
import numpy as np
from rigging.filesystem.buckets import filesystem_for

from .analysis import NATURAL
from .conditional_bias import predict
from .conditional_ensemble import BLENDS, RULE
from .conditional_report import ARMS, add_controls
from .history_ensemble import causal_bits
from .measure import Trial, grouped_trials, load_scorer, pack, parse_args, read_examples
from .native import TOKENIZER_REVISION, NativeScorer

VIEWS = ("4k", "full")
WIDTHS = {"ctx65k": 65_536, "ctx262k": 262_144}


class Method(StrEnum):
    FULL = "full_native"
    MIX = "two_native"
    CORRECTED = "two_conditional"


@dataclass(frozen=True)
class Bucket:
    view: str
    batch_size: int
    width: int
    target_width: int
    conditional_query_width: int


@dataclass(frozen=True)
class Batch:
    inputs: tuple[np.ndarray, np.ndarray, np.ndarray]
    rows: tuple[tuple[int, int], ...]  # (paired document index, real target length)
    prompt_tokens: int


type Groups = dict[Bucket, list[Batch]]


def select_pairs(groups, sources: list[str], per_source: int, stage: str) -> list[tuple[Trial, Trial]]:
    """Choose a fixed number per source in hashed ID order after checking both tokenized views."""
    by_doc = defaultdict(dict)
    for trials in groups.values():
        for trial in trials:
            doc = by_doc[trial.example.source, trial.example.uid]
            if trial.condition in doc:
                raise ValueError("Duplicate view for one document")
            doc[trial.condition] = trial
    eligible = defaultdict(list)
    for key, doc in by_doc.items():
        if doc.keys() != set(VIEWS) or doc["4k"].target_ids != doc["full"].target_ids:
            raise ValueError("Each document needs both views of the same target")
        if doc["full"].shape == (WIDTHS[stage], 512) and doc["full"].target_ids:
            eligible[key[0]].append(key)
    pairs = []
    for source in sources:
        keys = sorted(eligible[source], key=lambda key: hashlib.sha256(json.dumps(key).encode()).digest())
        if len(keys) < per_source:
            raise ValueError(f"Only {len(keys)} eligible {source} documents for {per_source} requested")
        pairs.extend((by_doc[key]["4k"], by_doc[key]["full"]) for key in keys[:per_source])
    return pairs


def prepare(pairs: list[tuple[Trial, Trial]], batch_tokens: int, devices: int, guard: int) -> Groups:
    """Apply the evaluation batch budget per device and retain pairing across shape buckets."""
    trials = defaultdict(list)
    for index, pair in enumerate(pairs):
        for trial in pair:
            trials[trial.condition, trial.shape].append((index, trial))
    groups = defaultdict(list)
    for (view, (width, targets)), rows in sorted(trials.items()):
        size = max(1, batch_tokens // width) * devices
        for chunk in batched(rows, size):
            inputs = pack(tuple(t for _, t in chunk), size)
            ids = tuple((i, len(t.target_ids)) for i, t in chunk)
            # predict trims only the correction query axis and skips empty banks.
            queries = 1 << (max(n for _, n in ids) - 1).bit_length() if inputs[1][:, 0].max() > guard else 0
            bucket = Bucket(view, size, width, targets, queries)
            groups[bucket].append(Batch(inputs, ids, sum(len(t.prompt_ids) for _, t in chunk)))
    return groups


def workload(groups: Groups) -> dict:
    """Count each scored target once, and each physical view in its own bucket."""
    buckets = []
    digest = hashlib.sha256()
    for bucket, batches in groups.items():
        for batch in batches:
            digest.update(json.dumps(batch.rows).encode())
            for array in batch.inputs:
                digest.update(array)
        docs = sum(len(b.rows) for b in batches)
        buckets.append(
            dict(
                **asdict(bucket),
                batches=len(batches),
                documents=docs,
                padded_rows=bucket.batch_size * len(batches) - docs,
                prompt_tokens=sum(b.prompt_tokens for b in batches),
                target_tokens=sum(n for b in batches for _, n in b.rows),
            )
        )
    full = [b for b in buckets if b["view"] == "full"]
    return dict(
        packed_sha256=digest.hexdigest(),
        documents=sum(b["documents"] for b in full),
        target_tokens=sum(b["target_tokens"] for b in full),
        full_prompt_tokens=sum(b["prompt_tokens"] for b in full),
        two_view_prompt_tokens=sum(b["prompt_tokens"] for b in buckets),
        buckets=buckets,
    )


@dataclass(frozen=True)
class Timing:
    method: Method
    seconds: float
    bucket_seconds: list[float | None]
    cpu_reduction_seconds: float


def reduce_bits(views: dict[str, dict[int, np.ndarray]]) -> float:
    """Apply the frozen recurrence independently per document when both views are present."""
    if "4k" not in views:
        return sum(float(bits.sum()) for bits in views["full"].values())
    return sum(float(causal_bits(np.stack((views["4k"][i], bits)), RULE)[-1].sum()) for i, bits in views["full"].items())


def time_pass(
    scorer: NativeScorer, groups: Groups, method: Method, *, guard: int, temperature: float, arm: str
) -> Timing:
    """Score the whole sample. Both predictors return synchronized host NumPy arrays."""
    column = tuple(ARMS).index(arm)
    views = defaultdict(dict)
    elapsed = []
    jax.block_until_ready(scorer.scoring_model)
    jax.effects_barrier()
    start = time.perf_counter()
    for bucket, batches in groups.items():
        if method == Method.FULL and bucket.view != "full":
            elapsed.append(None)
            continue
        before = time.perf_counter()
        for batch in batches:
            if method == Method.CORRECTED:
                logps, changes = predict(scorer, *batch.inputs, guard=guard, temperature=temperature)
                bits = -logps.astype(np.float64) / math.log(2) + changes[:, :, column]
            else:
                logps = scorer.score(*batch.inputs)
                bits = -logps.astype(np.float64) / math.log(2)
            if logps.shape != batch.inputs[2].shape or not np.isfinite(logps).all() or logps.max() > 1e-4:
                raise ValueError("Invalid native predictions")
            for row, (i, length) in enumerate(batch.rows):
                views[bucket.view][i] = bits[row, :length]
        elapsed.append(time.perf_counter() - before)
    reduction = time.perf_counter()
    total = reduce_bits(views)
    stop = time.perf_counter()
    if not math.isfinite(total):
        raise ValueError("Nonfinite total loss")
    return Timing(method, stop - start, elapsed, stop - reduction)


def order(repeat: int) -> tuple[Method, ...]:
    """Balance position in three rounds and predecessor in six."""
    methods = tuple(Method)
    if repeat // len(methods) % 2:
        methods = methods[::-1]
    offset = repeat % len(methods)
    return methods[offset:] + methods[:offset]


def summarize(rounds: list[list[Timing]], target_tokens: int) -> dict:
    """Pair ratios within each round before aggregating over repeats."""
    times = [{t.method: t.seconds for t in group} for group in rounds]
    result = {}
    for method in Method:
        seconds = [t[method] for t in times]
        result[method] = dict(
            median_seconds=median(seconds),
            min_seconds=min(seconds),
            max_seconds=max(seconds),
            scored_target_tokens_per_second=target_tokens / median(seconds),
            median_paired_ratio_vs_full=median(t[method] / t[Method.FULL] for t in times),
            median_paired_ratio_vs_two_native=median(t[method] / t[Method.MIX] for t in times),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_controls(parser)
    parser.set_defaults(history_guard=0)
    parser.add_argument("--arm", choices=BLENDS, default="blend_0125")
    parser.add_argument("--repeats", type=int, default=3)
    args = parse_args(parser=parser)
    sources = args.sources or ["book", "code"]
    per_source = args.per_source or 8
    if args.stage not in WIDTHS or args.continuous_cache or args.context_scales or args.token_losses:
        parser.error(
            "Timing requires native 65K or 262K scoring without extra cache, interpolation or per-token outputs"
        )
    if set(args.conditions or VIEWS) != set(VIEWS) or set(sources) - set(NATURAL) or len(sources) != len(set(sources)):
        parser.error("Use distinct natural sources and --conditions 4k full")
    if min(per_source, args.repeats, args.batch_tokens) < 1:
        parser.error("Use a positive sample, repeat count and batch budget")
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    start = time.perf_counter()
    digest, examples = read_examples(args.corpus, 0, sources)
    loaded = time.perf_counter()
    scorer, config, devices = load_scorer(args)
    jax.block_until_ready(scorer.scoring_model)
    restored = time.perf_counter()
    pairs = select_pairs(grouped_trials(scorer.tokenizer, examples, list(VIEWS)), sources, per_source, args.stage)
    tokenized = time.perf_counter()
    groups = prepare(pairs, args.batch_tokens, devices, args.history_guard)
    sample = workload(groups)
    packed = time.perf_counter()

    def run(method):
        timing = time_pass(
            scorer, groups, method, guard=args.history_guard, temperature=args.similarity_scale, arm=args.arm
        )
        print(method, round(timing.seconds, 3), "seconds", flush=True)
        return timing

    # MIX exercises every native signature, including the full-only path.
    warmup = [run(Method.MIX), run(Method.CORRECTED)]
    rounds = [[run(m) for m in order(i)] for i in range(args.repeats)]
    result = dict(
        benchmark="teacher_forced_scoring",
        dataset_hash=digest,
        checkpoint_path_sha256=hashlib.sha256(scorer.checkpoint.encode()).hexdigest(),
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
        devices=devices,
        device_kind=jax.local_devices()[0].device_kind,
        jax_version=jax.__version__,
        sources=sources,
        per_source=per_source,
        batch_tokens_per_device=args.batch_tokens,
        workload=sample,
        history_guard=args.history_guard,
        similarity_scale=args.similarity_scale,
        computed_arms=ARMS,
        selected_arm=args.arm,
        rule=asdict(RULE),
        setup_seconds=dict(
            read=loaded - start,
            restore=restored - loaded,
            tokenize_and_select=tokenized - restored,
            pack_and_hash=packed - tokenized,
        ),
        warmup_including_compilation=[asdict(t) for t in warmup],
        rounds=[[asdict(t) for t in group] for group in rounds],
        summary=summarize(rounds, sample["target_tokens"]),
    )
    with fs.open(key, "wt") as output:
        output.write(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
