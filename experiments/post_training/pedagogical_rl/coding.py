# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Generate APPS and LiveCodeBench attempts. Only a CPU grading worker executes submissions."""

import argparse
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict

import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.pedagogical_rl import programs
from experiments.post_training.pedagogical_rl.probe import decode, serve, tokenizer_for
from experiments.post_training.pedagogical_rl.regression import visible
from experiments.post_training.pedagogical_rl.snowball import MODEL, prompt

LOG = logging.getLogger(__name__)
LEAK = re.compile(r"\b(reference (solution|code)|provided (solution|code)|given (solution|code)|the hint)\b", re.I)
BUDGET = 2048
BATCH = 64


def run(source: str, output: str, mode: str, seed: int, *, weights: str = MODEL) -> None:
    configure_coreweave_s3()
    fs, path = fsspec.core.url_to_fs(output)
    if fs.exists(path):
        raise FileExistsError(output)
    if mode == "screen":
        rows = [r for r in programs.problems(source) if r.id.startswith("apps-")]
    elif mode == "teacher":
        rows = programs.hard(source, "train")
    else:
        rows = programs.hard(source, "test") + programs.hard(source, "live")
    draws = 1 if mode == "teacher" else 8
    tokenizer = tokenizer_for(weights)
    digests = []
    batch = []
    with serve(weights, tokenizer) as server, ThreadPoolExecutor(max_workers=256) as executor:
        server.wait_until_ready()
        requests = {}
        for i, row in enumerate(rows):
            prefix = prompt(tokenizer, row.teacher() if mode == "teacher" else row.student())
            for j in range(draws):
                key = seed + i * draws + j
                future = executor.submit(
                    decode,
                    server.server_url,
                    tokenizer,
                    prefix,
                    key,
                    BUDGET,
                    programs.LIMIT,
                    0.9 if mode == "teacher" else 0.6,
                )
                requests[future] = (row, key)
        total = len(requests)
        for i, future in enumerate(as_completed(requests), 1):
            row, key = requests.pop(future)
            ids, text, forced, finish = future.result()
            answer = visible(text)
            if mode == "teacher":
                lesson = row.lesson(text, finish)
                answer = lesson.code if lesson else ""
            code = answer if finish == "stop" and "```" in answer else ""
            batch.append(
                dict(
                    id=row.id,
                    seed=key,
                    code=code,
                    tokens=len(ids) - int(forced),
                    forced=forced,
                    truncated=finish == "length",
                    leak=bool(LEAK.search(text)),
                    ids=ids if mode == "teacher" else [],
                )
            )
            if len(batch) == BATCH or i == total:
                digests.append(programs.submit(fs, path, len(digests), batch))
                batch = []
                LOG.info("Sent %d/%d", i, total)
    evaluation = programs.Evaluation(mode, seed, draws, source, [row.id for row in rows], digests)
    fs.pipe_file(f"{path}/evaluation.json", json.dumps(asdict(evaluation)).encode())
    fs.pipe_file(f"{path}/sent.json", json.dumps(len(digests)).encode())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("screen", "teacher", "test"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    run(args.input, args.output, args.mode, args.seed)
