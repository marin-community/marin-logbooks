# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Code competition problems and student-facing lessons. Tests stay on grading workers."""

import hashlib
import json
import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass

import fsspec

from experiments.post_training.pedagogical_rl.regression import END_THINK, EOT, THINK, visible

APPS_REVISION = "21e74ddf8de1a21436da12e3e653065c5213e9d1"
LIVE_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
LIMIT = 8192
BLOCK = re.compile(r"```(?:python|py)?\s*\n(.+?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class CodeLesson:
    reasoning: str
    code: str

    def target(self) -> str:
        return f"{THINK}{self.reasoning}{END_THINK}\n{self.code}{EOT}"


@dataclass(frozen=True)
class Program:
    id: str
    question: str
    reference: str

    def student(self) -> str:
        return self.question + "\nReturn the complete Python solution in a single fenced python code block."

    def teacher(self) -> str:
        if not self.reference:
            raise ValueError("Training requires a passing solution")
        return f"""Teach a student to solve this programming problem. The student sees only the question.
Work privately first. Use the reference only to check your own judgment in private.
Then write a <student_thinking>...</student_thinking> block deriving the algorithm in the student's
voice. Never include the supplied solution or mention a reference in that block.
After the block give the full Python program in a single fenced python code block.

{self.question}

Private reference:
{self.reference}"""

    def lesson(self, text: str, finish: str) -> CodeLesson | None:
        match = re.fullmatch(r"\s*<student_thinking>(.+?)</student_thinking>\s*(```.+?```)\s*", visible(text), re.DOTALL)
        if not match or finish != "stop" or "<|" in match[0] or match[0].count("student_thinking") != 2:
            return None
        reasoning, code = match.groups()
        if not reasoning.strip() or not BLOCK.fullmatch(code) or code.count("```") != 2:
            return None
        return CodeLesson(reasoning.strip(), code)


def problems(root: str) -> list[Program]:
    with fsspec.open(f"{root}/problems.json", "rt") as fp:
        rows = json.load(fp)
    if rows["apps"] != APPS_REVISION or rows["live"] != LIVE_REVISION:
        raise ValueError("Changed code data revision")
    return [Program(**row) for row in rows["rows"]]


def submit(fs, path: str, index: int, rows: list[dict]) -> str:
    request = f"{path}/requests/{index}.json"
    if fs.exists(request):
        raise FileExistsError(request)
    data = json.dumps(rows).encode()
    fs.pipe_file(request, data)
    return hashlib.sha256(data).hexdigest()


def verdicts(fs, path: str, index: int, digest: str) -> list[bool]:
    name = f"{path}/verdicts/{index}.json"
    start = time.monotonic()
    while not fs.exists(name):
        if time.monotonic() - start > 600:
            raise TimeoutError("No response from CPU grader")
        time.sleep(1)
    result = json.loads(fs.cat_file(name))
    if result["sha256"] != digest:
        raise ValueError("Grader response does not match submitted answers")
    return result["passed"]


def hard(screen: str, split: str) -> list[Program]:
    """Reconstruct the first failures in the original randomized order."""
    with fsspec.open(f"{screen}/complete.json", "rt") as fp:
        summary = json.load(fp)
    if summary["mode"] != "screen" or summary["draws"] != 8:
        raise ValueError("Expected a complete code screen")
    all_problems = problems(summary["pool"])
    if split == "live":
        return [r for r in all_problems if r.id.startswith("live-")]
    selected = []
    for problem in all_problems:
        if problem.id.startswith(f"apps-{split}-"):
            scores = summary["scores"][problem.id]
            if len(scores) != 8:
                raise ValueError("Incomplete screening scores")
            if not any(scores):
                selected.append(problem)
    return selected[: 200 if split == "train" else 100]


@dataclass(frozen=True)
class Evaluation:
    mode: str
    seed: int
    draws: int
    pool: str
    problems: list[str]
    digests: list[str]


def summarize(fs, path: str, evaluation: Evaluation) -> None:
    """Verify and aggregate asynchronously generated submissions after grading."""
    seed, draws, digests = evaluation.seed, evaluation.draws, evaluation.digests
    scores = defaultdict(dict)
    stats = defaultdict(lambda: defaultdict(int))
    for i, digest in enumerate(digests):
        data = fs.cat_file(f"{path}/requests/{i}.json")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Submitted answers changed after generation")
        records = json.loads(data)
        passed = verdicts(fs, path, i, digest)
        for record, ok in zip(records, passed, strict=True):
            key = record["id"]
            if record["seed"] in scores[key]:
                raise ValueError("Duplicate submission")
            scores[key][record["seed"]] = ok
            group = stats[key.split("-")[0]]
            for column in ("tokens", "truncated", "forced", "leak"):
                group[column] += record[column]
            group["correct"] += ok
    if set(scores) != set(evaluation.problems):
        raise ValueError("Missing code problems")
    for i, key in enumerate(evaluation.problems):
        values = scores[key]
        if sorted(values) != list(range(seed + i * draws, seed + (i + 1) * draws)):
            raise ValueError("Incomplete samples")
        group = stats[key.split("-")[0]]
        group["problems"] += 1
        group["solved"] += any(values.values())
    for split in ("apps-train", "apps-test", "live"):
        logging.info(
            "%s unsolved %d", split, sum(k.startswith(split + "-") and not any(v.values()) for k, v in scores.items())
        )
    summary = dict(
        mode=evaluation.mode,
        seed=seed,
        draws=draws,
        pool=evaluation.pool,
        stats=stats,
        digests=digests,
        scores={key: [v[i] for i in sorted(v)] for key, v in scores.items()},
    )
    logging.info("Code results %s", json.dumps(stats))
    fs.pipe_file(f"{path}/complete.json", json.dumps(summary).encode())
