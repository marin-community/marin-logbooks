# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Screen MATH problems for Snowball failures or estimate contest pass@4."""

import argparse
import json
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3
from verifyit.modes.extract import extract_boxed

from experiments.post_training.pedagogical_rl.contest import MAX_TOKENS, problems, unsolved
from experiments.post_training.pedagogical_rl.probe import decode, serve, tokenizer_for
from experiments.post_training.pedagogical_rl.regression import LEAK, visible
from experiments.post_training.pedagogical_rl.snowball import MODEL, prompt

LOG = logging.getLogger(__name__)
BUDGET = 8192
TEMPERATURE = 0.6


def run(
    output: str, split: str, seed: int, *, weights: str = MODEL, screen: str | None = None, teacher_draws: int = 1
) -> None:
    configure_coreweave_s3()
    fs, root = fsspec.core.url_to_fs(output)
    if fs.exists(root):
        raise FileExistsError(output)
    if split == "teacher":
        if not screen:
            raise ValueError("A teacher needs the completed training screen")
        rows, draws = unsolved(screen), teacher_draws
    else:
        train, test = problems()
        rows, draws = (train, 8) if split == "train" else (test, 4)
    tokenizer = tokenizer_for(weights)
    records = defaultdict(list)
    with serve(weights, tokenizer) as server:
        server.wait_until_ready()
        with ThreadPoolExecutor(max_workers=256) as pool:
            tasks = {}
            for index, row in enumerate(rows):
                prefix = prompt(tokenizer, row.teacher() if split == "teacher" else row.student())
                for j in range(draws):
                    key = seed + index * draws + j
                    future = pool.submit(
                        decode, server.server_url, tokenizer, prefix, key, BUDGET, MAX_TOKENS, TEMPERATURE
                    )
                    tasks[future] = (row, key)
            count = len(tasks)
            for i, future in enumerate(as_completed(tasks), 1):
                row, key = tasks.pop(future)
                tokens, text, forced, finish = future.result()
                if split == "teacher":
                    demo = row.lesson(text, finish)
                    answer = demo.target() if demo else ""
                else:
                    answer = text
                result = dict(
                    id=row.id,
                    seed=key,
                    correct=row.correct(answer, finish),
                    tokens=len(tokens) - int(forced),
                    forced=forced,
                    finish=finish,
                    leak=bool(LEAK.search(text)),
                    boxed=bool(extract_boxed(visible(answer))),
                )
                records[row.id].append(result)
                fs.pipe_file(f"{root}/{row.id}-{key}.json", json.dumps(dict(result, ids=tokens)).encode())
                if i % 100 == 0:
                    LOG.info("Stored %d/%d", i, count)
    if len(records) != len(rows) or any(len(samples) != draws for samples in records.values()):
        raise RuntimeError("Incomplete sample set")
    rates = {}
    for subset in sorted({row.id.split("-")[0] for row in rows}):
        groups = [samples for key, samples in records.items() if key.startswith(subset + "-")]
        flat = [r for samples in groups for r in samples]
        rates[subset] = dict(
            problems=len(groups),
            solved=sum(any(r["correct"] for r in samples) for samples in groups),
            correct=sum(r["correct"] for r in flat),
            boxed=sum(r["boxed"] for r in flat),
            leaks=sum(r["leak"] for r in flat),
            truncated=sum(r["finish"] == "length" for r in flat),
            tokens=sum(r["tokens"] for r in flat),
        )
    summary = dict(split=split, seed=seed, draws=draws, results=rates, screen=screen)
    LOG.info("contest %s", json.dumps(summary))
    fs.pipe_file(f"{root}/scores.json", json.dumps(records).encode())
    fs.pipe_file(f"{root}/complete.json", json.dumps(summary).encode())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", required=True, choices=("train", "test", "teacher"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--screen")
    parser.add_argument("--teacher-draws", type=int, choices=(1, 16), default=1)
    args = parser.parse_args()
    run(args.output, args.split, args.seed, screen=args.screen, teacher_draws=args.teacher_draws)
