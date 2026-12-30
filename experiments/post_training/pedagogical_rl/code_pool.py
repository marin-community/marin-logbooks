# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build a fixed pool for hard-code screening with sandbox-verified APPS references."""

import argparse
import asyncio
import json
import logging
import random
import re
import zlib
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import fsspec
import requests
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.evaluation.benchmarks.livecodebench import private_test_cases
from experiments.post_training.pedagogical_rl.judge import check, grade, grader_factory
from experiments.post_training.pedagogical_rl.programs import APPS_REVISION, LIVE_REVISION, Program
from experiments.post_training.task_curation.datasets.skyrl.code import lcb_test_cases

LOG = logging.getLogger(__name__)
EXCLUDE = re.compile(
    r"crypt|cipher|password|malware|exploit|vulnerab|hacking|backdoor|private key|\brsa\b|discrete log|"
    r"factorization|prime factor|elliptic curve|virus|bioweapon|<\||\x00",
    re.IGNORECASE,
)


def rows(repo: str, revision: str, file: str) -> Iterator[dict]:
    with requests.get(
        f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}.jsonl", stream=True, timeout=180
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(1 << 20):
            yield json.loads(line)


def candidates(split: str) -> Iterator[tuple[Program, bytes]]:
    if split == "live":
        for file in ("test6", "test5", "test4"):
            for index, row in enumerate(rows("livecodebench/code_generation_lite", LIVE_REVISION, file)):
                if row["difficulty"] != "hard" or EXCLUDE.search(row["question_content"]):
                    continue
                cases = json.loads(row["public_test_cases"]) + private_test_cases(row["private_test_cases"])
                name = json.loads(row["metadata"]).get("func_name")
                if name is not None:
                    cases = [dict(case, metadata={"func_name": name}) for case in cases]
                question = statement(row["question_content"], row["starter_code"])
                problem = Program(f"live-{file}-{index}", question, "")
                yield problem, zlib.compress(json.dumps(lcb_test_cases(cases)).encode())
        return
    for row in rows("codeparrot/apps", APPS_REVISION, split):
        if not row["solutions"] or not row["input_output"] or EXCLUDE.search(row["question"]):
            continue
        try:
            solutions = json.loads(row["solutions"])
            cases = json.loads(row["input_output"])
            encoded = json.dumps(cases, allow_nan=False).encode()
        except ValueError:
            continue
        if (
            not isinstance(cases, dict)
            or not cases.get("inputs")
            or len(cases["inputs"]) != len(cases.get("outputs", []))
        ):
            continue
        if not solutions or not isinstance(solutions[0], str) or len(solutions[0]) > 6000 or len(encoded) > 4000000:
            continue
        if EXCLUDE.search(solutions[0]) or "```" in solutions[0]:
            continue
        question = statement(row["question"], row["starter_code"])
        reference = f"```python\n{solutions[0]}\n```"
        yield Program(f"apps-{split}-{row['id']}", question, reference), zlib.compress(encoded)


def statement(question: str, starter: str) -> str:
    if starter:
        return question + "\n\nUse this signature:\n```python\n" + starter + "\n```"
    return question + "\nRead from stdin and write to stdout."


async def run(root: str, directory: Path) -> None:
    configure_coreweave_s3()
    fs, base = fsspec.core.url_to_fs(root)
    if fs.exists(base):
        raise FileExistsError(root)
    factory = grader_factory(directory)
    await check(factory)
    selected = []
    seen = set()
    rng = random.Random(224)
    for split, target in (("train", 1024), ("test", 512), ("live", 100)):
        pool = [(row, tests) for row, tests in candidates(split) if len(row.question) <= 6500]
        rng.shuffle(pool)
        LOG.info("%s eligible pool %d", split, len(pool))
        count = 0
        for start in range(0, len(pool), 16):
            batch = pool[start : start + 16]
            if split == "live":
                passing = [True] * len(batch)
            else:
                passing = await asyncio.gather(
                    *(grade(factory, json.loads(zlib.decompress(tests)), row.reference) for row, tests in batch)
                )
            for (row, tests), passed in zip(batch, passing, strict=True):
                key = "".join(row.question.split()).lower()
                if not passed or key in seen:
                    continue
                seen.add(key)
                selected.append(asdict(row if split == "train" else Program(row.id, row.question, "")))
                fs.pipe_file(f"{base}/cases/{row.id}.zlib", tests)
                count += 1
                if count == target:
                    break
            if count == target:
                break
            if start % 128 == 0:
                LOG.info("%s checked %d accepted %d", split, start + len(batch), count)
        LOG.info("%s accepted %d", split, count)
        if count < min(100, target):
            raise RuntimeError("Too few usable tasks")
    if len({r["id"] for r in selected}) != len(selected):
        raise RuntimeError("Duplicate problem IDs")
    result = dict(apps=APPS_REVISION, live=LIVE_REVISION, rows=selected)
    fs.pipe_file(f"{base}/problems.json", json.dumps(result).encode())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        asyncio.run(run(args.output, Path(tmp)))
