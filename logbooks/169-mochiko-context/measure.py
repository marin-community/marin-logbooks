# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run paired BPB measurements. A single output file describes one checkpoint and one frozen cohort."""

import argparse
import gzip
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import batched

import numpy as np
from rigging.filesystem.buckets import filesystem_for

from .corpus import Example, encode


@dataclass(frozen=True)
class Trial:
    example: Example
    condition: str
    prompt_ids: list[int]
    target_ids: list[int]

    @property
    def shape(self) -> tuple[int, int]:
        length = len(self.prompt_ids) + len(self.target_ids) - 1
        width = 1 << max(12, (length - 1).bit_length())
        if self.example.source == "lookup":
            return width, 16
        return width, 1 << max(9, (len(self.target_ids) - 1).bit_length())


def pack(trials: tuple[Trial, ...], batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right-pad sequences, causal predictor positions and targets for a static shape."""
    seq_len, n_targets = trials[0].shape
    tokens = np.zeros((batch_size, seq_len), dtype=np.int32)
    positions = np.zeros((batch_size, n_targets), dtype=np.int32)
    targets = np.zeros_like(positions)
    for i, trial in enumerate(trials):
        prompt, target = trial.prompt_ids, trial.target_ids
        end = len(prompt) + len(target) - 1
        tokens[i, :end] = prompt + target[:-1]
        positions[i, : len(target)] = np.arange(len(prompt) - 1, end)
        targets[i, : len(target)] = target
    return tokens, positions, targets


def read_examples(path: str, limit: int, sources: list[str] | None) -> tuple[str, list[Example]]:
    fs, key = filesystem_for(path)
    digest = hashlib.sha256()
    counts = Counter()
    examples = []
    with fs.open(key, "rb") as raw, gzip.GzipFile(fileobj=raw) as stream:
        for line in stream:
            digest.update(line)
            ex = Example(**json.loads(line))
            if sources and ex.source not in sources:
                continue
            if limit and counts[ex.source] >= limit:
                continue
            examples.append(ex)
            counts[ex.source] += 1
    if not examples or (sources and set(counts) != set(sources)):
        raise ValueError(f"Missing requested examples: {counts}")
    print("cohort", counts, digest.hexdigest(), flush=True)
    return digest.hexdigest(), examples


def grouped_trials(tokenizer, examples: list[Example], conditions: list[str] | None):
    groups = defaultdict(list)
    for ex in examples:
        target = encode(tokenizer, ex.target)
        if not target or tokenizer.decode(target, clean_up_tokenization_spaces=False) != ex.target:
            raise ValueError(f"Non-reversible target {ex.source}/{ex.uid}")
        for condition, prompt in ex.prompts.items():
            if conditions and condition not in conditions:
                continue
            ids = encode(tokenizer, prompt)
            if not ids or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != prompt:
                raise ValueError(f"Non-reversible prompt {ex.source}/{ex.uid}/{condition}")
            trial = Trial(ex, condition, ids, target)
            groups[trial.shape].append(trial)
    if not groups:
        raise ValueError("No conditions matched")
    return groups


def measure(scorer, groups, batch_tokens: int, *, num_devices: int = 1) -> list[dict]:
    results = []
    for (width, n_targets), trials in sorted(groups.items()):
        start = time.monotonic()
        batch_size = max(1, batch_tokens // width) * num_devices
        print("start", len(trials), (batch_size, width, n_targets), flush=True)
        for index, chunk in enumerate(batched(trials, batch_size)):
            tokens, positions, targets = pack(chunk, batch_size)
            predicted = None
            if chunk[0].example.source == "lookup":
                logps, predicted = scorer.score_greedy(tokens, positions, targets)
            else:
                logps = scorer.score(tokens, positions, targets)
            if logps.shape != targets.shape or not np.isfinite(logps).all() or logps.max() > 1e-4:
                raise ValueError(f"Invalid log probabilities at batch {index}")
            for i, trial in enumerate(chunk):
                ex = trial.example
                n = len(trial.target_ids)
                scores = -logps[i, :n].astype(np.float64) / math.log(2)
                raw = ex.target.encode()
                # A greedy continuation is exact iff every next token along the reference path is its argmax.
                exact = None if predicted is None else bool(np.array_equal(predicted[i, :n], targets[i, :n]))
                results.append(
                    dict(
                        source=ex.source,
                        uid=ex.uid,
                        condition=trial.condition,
                        distance=ex.distance,
                        needles=ex.needles,
                        prompt_hash=hashlib.sha256(ex.prompts[trial.condition].encode()).hexdigest(),
                        target_hash=hashlib.sha256(raw).hexdigest(),
                        prompt_tokens=len(trial.prompt_ids),
                        n_bytes=len(raw),
                        n_tokens=n,
                        bits=float(scores.sum()),
                        first_bits=float(scores[0]),
                        greedy_exact=exact,
                    )
                )
            if index % 25 == 0:
                print("batch", index, "elapsed", round(time.monotonic() - start, 2), flush=True)
        print("finished", width, n_targets, "elapsed", round(time.monotonic() - start, 2), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", required=True)
    parser.add_argument("--stage", required=True, choices=("ctx4k", "ctx16k", "ctx65k", "ctx262k", "qwen"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--qk", type=float)
    parser.add_argument("--batch-tokens", type=int, default=16384)
    parser.add_argument("--per-source", type=int, default=0)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--sources", nargs="+")
    args = parser.parse_args()
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    digest, examples = read_examples(args.corpus, args.per_source, args.sources)
    if args.stage == "qwen":
        from .qwen import QwenScorer  # noqa: PLC0415 - PyTorch is optional on JAX workers.

        if args.checkpoint or args.qk:
            raise ValueError("Qwen uses the pinned checkpoint and native attention settings")
        scorer = QwenScorer(args.size)
        devices = 1
    else:
        from .native import NativeScorer  # noqa: PLC0415 - jax-triton clears the PyTorch kernel cache directory.

        scorer = NativeScorer(args.size, args.stage, args.checkpoint, qk_mult=args.qk)
        devices = scorer.mesh.size
    print("loaded", scorer.checkpoint, flush=True)
    groups = grouped_trials(scorer.tokenizer, examples, args.conditions)
    results = measure(scorer, groups, args.batch_tokens, num_devices=devices)
    with fs.open(key, "wt") as output:
        for row in results:
            row.update(dataset_hash=digest, checkpoint=scorer.checkpoint, stage=args.stage, qk=args.qk, size=args.size)
            output.write(json.dumps(row, allow_nan=False) + "\n")
    print("wrote", len(results), args.out, flush=True)


if __name__ == "__main__":
    main()
