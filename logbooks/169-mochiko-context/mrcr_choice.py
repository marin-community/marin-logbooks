# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pairwise MRCR choices at the first token where the requested answer and a foil differ.

Build a frozen panel from the original corpus, score it with the measure CLI flags,
then analyze one or more score files. Loss is binary cross-entropy in bits, with
one bit for equal odds. Each query gets one vote regardless of its number of foils.
"""

import argparse
import gzip
import hashlib
import json
import math
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from itertools import batched
from pathlib import Path

import numpy as np
from rigging.filesystem.buckets import filesystem_for

from .analysis import ATTENTION_FIELDS, RESAMPLES, SEED, _estimate
from .corpus import MRCR, Example, encode, parquet_rows
from .measure import grouped_trials, pack, parse_args, read_examples, warn_if_short_scaled

CONDITIONS = ("4k", "full")
NEEDLES = (2, 4, 8)
PAIR_COLUMNS = 2 * max(NEEDLES)
type SummaryRow = dict[str, str | int | float | None | dict[str, float]]


@dataclass(frozen=True, kw_only=True)
class Choice(Example):
    foils: list[str]


def choices(examples: Sequence[Example]) -> list[Choice]:
    """Recover every other answer to the identical user turn from the official row."""
    from .mrcr import _controls  # noqa: PLC0415 - panel builders pull in JAX, which changes the Qwen Triton cache.

    shards = defaultdict(dict)
    for ex in examples:
        n, shard, index = map(int, ex.uid.split("-"))
        if ex.source != "mrcr" or n != ex.needles or n not in NEEDLES or shard not in (0, 1):
            raise ValueError(f"Invalid MRCR identity {ex.uid}")
        shards[n, shard][index] = ex
    result = {}
    for (n, shard), pending in shards.items():
        for index, row in enumerate(parquet_rows("openai/mrcr", MRCR, f"{n}needle/{n}needle_{shard}.parquet")):
            if index not in pending:
                continue
            ex = pending.pop(index)
            _controls(ex, row)  # Verify the frozen roles, requested answer, query, nonce and suffix.
            turns = json.loads(row["prompt"])
            selected = row["desired_msg_index"]
            foils = [
                turns[i + 1]["content"]
                for i in range(1, len(turns) - 1, 2)
                if i != selected and turns[i]["content"] == turns[selected]["content"]
            ]
            prompts = {c: ex.prompts[c] for c in CONDITIONS}
            result[ex.uid] = Choice(ex.source, ex.uid, prompts, ex.target, ex.distance, ex.needles, foils=foils)
            if not pending:
                break
    if len(result) != len(examples):
        raise ValueError("Missing or duplicate MRCR rows")
    return [result[ex.uid] for ex in examples]


def read_panel(path: str) -> tuple[str, list[Choice]]:
    fs, key = filesystem_for(path)
    digest = hashlib.sha256()
    cases = {}
    with fs.open(key, "rb") as raw, gzip.GzipFile(fileobj=raw) as stream:
        for line in stream:
            digest.update(line)
            ex = Choice(**json.loads(line))
            if ex.uid in cases or ex.source != "mrcr" or ex.prompts.keys() != set(CONDITIONS):
                raise ValueError(f"Invalid or duplicate choice {ex.uid}")
            if ex.needles not in NEEDLES or len(ex.foils) + 1 != ex.needles or ex.target in ex.foils:
                raise ValueError(f"Invalid competing answers for {ex.uid}")
            cases[ex.uid] = ex
    if not cases:
        raise ValueError("Empty choice panel")
    return digest.hexdigest(), list(cases.values())


def _decision(tokenizer, gold: list[int], foil: str) -> tuple[int, int]:
    other = encode(tokenizer, foil)
    if tokenizer.decode(other, clean_up_tokenization_spaces=False) != foil:
        raise ValueError("Non-reversible foil")
    for index, (a, b) in enumerate(zip(gold, other, strict=False)):
        if a != b:
            return index, b
    raise ValueError("Identical or prefix-related answers have no pair of different tokens")


def score_choices(scorer, examples: list[Choice], batch_tokens: int, *, num_devices: int = 1, floor: int | None = None):
    """Score all foils in one causal pass per prompt. Save natural log probabilities in turn order."""
    groups = defaultdict(list)
    pairs = {}
    foils = {ex.uid: ex.foils for ex in examples}
    for trials in grouped_trials(scorer.tokenizer, examples, list(CONDITIONS)).values():
        for trial in trials:
            uid = trial.example.uid
            if uid not in pairs:
                pairs[uid] = [_decision(scorer.tokenizer, trial.target_ids, x) for x in foils[uid]]
            last = max(k for k, _ in pairs[uid])
            clipped = replace(trial, target_ids=trial.target_ids[: last + 1])
            groups[clipped.shape].append(clipped)
    if floor is not None:
        warn_if_short_scaled(groups, floor)
    results = []
    for (width, _), trials in sorted(groups.items()):
        batch_size = max(1, batch_tokens // width) * num_devices
        print("scoring", len(trials), "prompts", (batch_size, width), flush=True)
        for chunk in batched(trials, batch_size):
            tokens, _, _ = pack(chunk, batch_size)
            positions = np.zeros((batch_size, PAIR_COLUMNS), dtype=np.int32)
            labels = np.zeros_like(positions)
            for i, trial in enumerate(chunk):
                for j, (k, foil) in enumerate(pairs[trial.example.uid]):
                    # Both alternatives use exactly the prompt and their common prefix of k tokens.
                    # Later decisions can share the gold path because the decoder is causal.
                    positions[i, 2 * j : 2 * j + 2] = len(trial.prompt_ids) + k - 1
                    labels[i, 2 * j : 2 * j + 2] = trial.target_ids[k], foil
            logps = scorer.score(tokens, positions, labels)
            if logps.shape != labels.shape or not np.isfinite(logps).all() or logps.max() > 1e-4:
                raise ValueError("Invalid choice log probabilities")
            for i, trial in enumerate(chunk):
                ex = trial.example
                prefix = [k for k, _ in pairs[ex.uid]]
                results.append(
                    dict(
                        uid=ex.uid,
                        condition=trial.condition,
                        needles=ex.needles,
                        distance=ex.distance,
                        prompt_tokens=len(trial.prompt_ids),
                        prefix_tokens=prefix,
                        logp_pairs=logps[i, : 2 * len(prefix)].reshape(-1, 2).tolist(),
                    )
                )
    return results


def _worker(args: argparse.Namespace) -> None:
    if args.sources or args.conditions or args.per_source:
        raise ValueError("Score all queries and both conditions on the frozen choice panel")
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    digest, examples = read_panel(args.corpus)
    if args.stage == "qwen":
        from .qwen import QwenScorer  # noqa: PLC0415 - torch is optional on JAX workers.

        scorer = QwenScorer(args.size)
        config = None
        devices = 1
    else:
        from .native import NativeScorer  # noqa: PLC0415 - isolate the JAX and torch Triton caches.

        scorer = NativeScorer(args.size, args.stage, args.checkpoint, qk_mult=args.qk, log_scale=args.log_scale)
        config = scorer.model.config
        devices = scorer.mesh.size
    floor = config.log_scaling_n_floor if config is not None else None
    rows = score_choices(scorer, examples, args.batch_tokens, num_devices=devices, floor=floor)
    with fs.open(key, "wt") as out:
        for row in rows:
            row.update(
                dataset_hash=digest,
                checkpoint=scorer.checkpoint,
                stage=args.stage,
                qk=args.qk,
                size=args.size,
                log_scaling_n_floor=floor,
                log_scaling_alpha=config.log_scaling_alpha if config is not None else None,
                log_scaling_power=config.log_scaling_power if config is not None else None,
            )
            out.write(json.dumps(row, allow_nan=False) + "\n")
    print("wrote", len(rows), args.out, flush=True)


def _metrics(path: Path, digest: str, examples: list[Choice]) -> np.ndarray:
    """Return mean binary CE (bits) and pair accuracy per query and condition."""
    scores = {}
    settings = set()
    with path.open() as data:
        for line in data:
            r = json.loads(line)
            key = r["uid"], r["condition"]
            if key in scores or r["dataset_hash"] != digest:
                raise ValueError(f"Duplicate score or different panel for {key}")
            scores[key] = r
            settings.add(tuple(r[k] for k in ("checkpoint", "size", *ATTENTION_FIELDS)))
    if len(settings) != 1 or scores.keys() != {(ex.uid, c) for ex in examples for c in CONDITIONS}:
        raise ValueError(f"Mixed settings or incomplete choices in {path}")
    values = np.empty((len(examples), 2, 2))
    for i, ex in enumerate(examples):
        prefix = scores[ex.uid, "full"]["prefix_tokens"]
        for j, condition in enumerate(CONDITIONS):
            row = scores[ex.uid, condition]
            pairs = np.asarray(row["logp_pairs"], dtype=np.float64)
            if row["prefix_tokens"] != prefix or len(prefix) != len(ex.foils) or pairs.shape != (len(prefix), 2):
                raise ValueError(f"Unpaired choices for {ex.uid}")
            if not np.isfinite(pairs).all() or pairs.max() > 1e-4:
                raise ValueError(f"Invalid log probabilities for {ex.uid}")
            odds = pairs[:, 0] - pairs[:, 1]
            values[i, j] = np.logaddexp(0, -odds).mean() / math.log(2), (0.5 + 0.5 * np.sign(odds)).mean()
    return values


def summarize(corpus: str, paths: Sequence[Path]) -> list[dict]:
    """Bootstrap paired query means within needle counts, comparing files to the first."""
    digest, examples = read_panel(corpus)
    values = np.stack([_metrics(path, digest, examples) for path in paths], axis=1)
    rng = np.random.default_rng(SEED)
    weights = np.ones((RESAMPLES + 1, len(examples)))
    strata = {}
    for n in NEEDLES:
        indices = [i for i, ex in enumerate(examples) if ex.needles == n]
        if indices:
            strata[n] = indices
            k = len(indices)
            weights[1:, indices] = rng.multinomial(k, np.full(k, 1 / k), size=RESAMPLES)
    result = []
    for n, indices in [(None, list(range(len(examples)))), *strata.items()]:
        samples = np.einsum("dq,qmcs->dmcs", weights[:, indices] / len(indices), values[indices])
        short, full = samples[:, :, 0], samples[:, :, 1]
        metrics = dict(
            short_ce_bits=short[:, :, 0],
            full_ce_bits=full[:, :, 0],
            gain_bits=short[:, :, 0] - full[:, :, 0],
            short_accuracy=short[:, :, 1],
            full_accuracy=full[:, :, 1],
        )
        for j, path in enumerate(paths):
            row: SummaryRow = dict(model=str(path), needles=n, queries=len(indices))
            for key, draws in metrics.items():
                row[key] = asdict(_estimate(draws[:, j]))
                if j:
                    row["delta_" + key] = asdict(_estimate(draws[:, j] - draws[:, 0]))
            result.append(row)
    return result


def main():
    if sys.argv[1:2] == ["score"]:
        _worker(parse_args(sys.argv[2:]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--corpus", required=True)
    build.add_argument("--out", type=Path, required=True)
    commands.add_parser("score", help="Use score --help for the measure flags")
    analyze = commands.add_parser("analyze")
    analyze.add_argument("--corpus", required=True)
    analyze.add_argument("scores", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        from .long_agents import write_panel  # noqa: PLC0415 - keep JAX imports off Qwen workers.

        _, examples = read_examples(args.corpus, 0, ["mrcr"])
        print("MRCR choices", len(examples), "dataset_hash", write_panel(args.out, choices(examples)))
    else:
        for row in summarize(args.corpus, args.scores):
            print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
