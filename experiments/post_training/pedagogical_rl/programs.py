# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Code competition problems and student-facing lessons. Tests stay on grading workers."""

import hashlib
import json
import re
import time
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
