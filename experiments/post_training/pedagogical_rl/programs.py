# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Code competition problems and student-facing lessons. Tests stay on grading workers."""

import json
import re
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
