# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate eight Snowball product predictions per reaction on held-out product scaffolds."""

import argparse
import json
import logging
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import fsspec
import yaml
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.pedagogical_rl.probe import decode, serve, tokenizer_for
from experiments.post_training.pedagogical_rl.reactions import BUDGET, LIMIT, REVISION, splits
from experiments.post_training.pedagogical_rl.regression import LEAK, WINDOW
from experiments.post_training.pedagogical_rl.snowball import MODEL, prompt

LOG = logging.getLogger(__name__)
DRAWS = 8


def untrained(output: str, seed: int) -> None:
    """Sample an untrained teacher on the same 110 batches of training problems as phase one."""
    configure_coreweave_s3()
    fs, path = fsspec.core.url_to_fs(output)
    if fs.exists(path):
        raise FileExistsError(output)
    rows = splits()[0]
    rng = random.Random(seed)
    tokenizer = tokenizer_for(MODEL)
    steps = 110
    prompts = 8
    samples = 4
    config = dict(data_revision=REVISION, method="untrained", steps=steps, prompts=prompts, samples=samples, seed=seed)
    fs.pipe_file(f"{path}/recipe.yaml", yaml.safe_dump(config).encode())
    correct = tokens = truncated = 0
    batches = defaultdict(dict)
    with serve(MODEL, tokenizer) as server, ThreadPoolExecutor(max_workers=256) as pool:
        server.wait_until_ready()
        tasks = {}
        for step in range(1, steps + 1):
            group = [row for row in rng.sample(rows, prompts) for _ in range(samples)]
            for i, row in enumerate(group):
                prefix = prompt(tokenizer, row.teacher())
                future = pool.submit(
                    decode, server.server_url, tokenizer, prefix, seed + 1000 * step + i, BUDGET, LIMIT, 0.9
                )
                tasks[future] = (step, i, row)
        for n, future in enumerate(as_completed(tasks), 1):
            step, i, row = tasks.pop(future)
            ids, text, forced, finish = future.result()
            lesson = row.lesson(text, finish)
            passed = bool(
                lesson
                and row.correct(lesson.target(), finish)
                and len(tokenizer.encode(lesson.reasoning, add_special_tokens=False)) >= WINDOW
            )
            tokens += len(ids) - int(forced)
            truncated += int(finish == "length")
            correct += int(passed)
            batches[step][i] = dict(id=row.id, actions=ids, finish=finish, accuracy=float(passed))
            if len(batches[step]) == prompts * samples:
                records = [batches[step][j] for j in range(prompts * samples)]
                fs.pipe_file(f"{path}/rollouts/{step}.json", json.dumps(records).encode())
                del batches[step]
            if n % 200 == 0:
                LOG.info("Stored %d/%d, accepted %d", n, steps * prompts * samples, correct)
    if batches:
        raise RuntimeError("Incomplete sample set")
    summary = dict(steps=steps, correct=correct, tokens=tokens, truncated=truncated)
    fs.pipe_file(f"{path}/complete.json", json.dumps(summary).encode())
    LOG.info("Untrained %s", summary)


def evaluate(output: str, split: str, seed: int, *, weights: str = MODEL) -> None:
    configure_coreweave_s3()
    fs, path = fsspec.core.url_to_fs(output)
    if fs.exists(path):
        raise FileExistsError(output)
    _, validation, test = splits()
    rows = validation if split == "validation" else test
    tokenizer = tokenizer_for(weights)
    hits = defaultdict(int)
    tokens = leaks = truncated = forced = 0
    with serve(weights, tokenizer) as server:
        server.wait_until_ready()
        with ThreadPoolExecutor(max_workers=256) as pool:
            tasks = {}
            for i, row in enumerate(rows):
                prefix = prompt(tokenizer, row.student())
                for draw in range(DRAWS):
                    key = seed + i * DRAWS + draw
                    future = pool.submit(decode, server.server_url, tokenizer, prefix, key, BUDGET, LIMIT, 0.9)
                    tasks[future] = row, key
            for index, future in enumerate(as_completed(tasks), 1):
                row, key = tasks.pop(future)
                ids, text, close, finish = future.result()
                correct = row.correct(text, finish)
                hits[row.id] += int(correct)
                leak = bool(LEAK.search(text))
                leaks += int(leak)
                tokens += len(ids) - int(close)
                truncated += int(finish == "length")
                forced += int(close)
                record = dict(id=row.id, seed=key, ids=ids, finish=finish, forced=close, correct=correct, leak=leak)
                fs.pipe_file(f"{path}/{row.id}-{key}.json", json.dumps(record).encode())
                if index % 200 == 0:
                    LOG.info("Stored %d/%d", index, len(rows) * DRAWS)
    assert len(hits) == len(rows)
    summary = dict(
        revision=REVISION,
        split=split,
        seed=seed,
        count=len(rows),
        draws=DRAWS,
        tokens=tokens,
        leaks=leaks,
        forced=forced,
        truncated=truncated,
        correct=sum(hits.values()),
        solved=sum(n > 0 for n in hits.values()),
    )
    LOG.info("products %s", json.dumps(summary))
    fs.pipe_file(f"{path}/complete.json", json.dumps(summary).encode())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", required=True, choices=("validation", "test", "untrained"))
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    if args.split == "untrained":
        untrained(args.output, args.seed)
    else:
        evaluate(args.output, args.split, args.seed)
