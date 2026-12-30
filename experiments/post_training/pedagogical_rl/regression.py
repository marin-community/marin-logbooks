# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Math-error regression for Snowball Pedagogical RL."""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from statistics import fmean, pvariance

import requests

DATA_REVISION = "1ff64ccb739067071c3c73104cccb1ba12e9728d"
DATA_URL = f"https://huggingface.co/datasets/dianetc/rir-paper-data/resolve/{DATA_REVISION}/math_error_regression.json"
DATA_SHA256 = "4fcae0caff279d08645b9378eeac65a83b2a5114a2caff87563fd2a8a574aee2"
THINK = "<|start_think|>"
END_THINK = "<|end_think|>"
EOT = "<|eot_id|>"
WINDOW = 10
LEAK = re.compile(r"\b(reference score|gold score|given score|the hint|was provided|provided score)\b", re.I)
SCORE = re.compile(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*</score>")
LESSON = re.compile(
    r"\s*<student_thinking>(.+?)</student_thinking>\s*(<feedback>.+?</feedback>\s*<score>[^<]+</score>)\s*",
    re.DOTALL,
)
INSTRUCTION = """Find the first mathematical or logical error in the candidate solution.
Estimate its position from 0 to 10. Use the midpoint of the first erroneous step as a fraction of the
total solution length in characters, multiplied by 10. Explain the error in <feedback>...</feedback>
then give the numeric estimate in <score>...</score>."""


@dataclass(frozen=True)
class Example:
    id: str
    problem: str
    solution: str
    score: float

    def student(self) -> str:
        return f"{INSTRUCTION}\n\nProblem:\n{self.problem}\n\nCandidate solution:\n{self.solution}"

    def privileged(self) -> str:
        return f"{self.student()}\n\nThe reference score is {self.score} out of 10."

    def teacher(self) -> str:
        return f"""Teach a student to evaluate this candidate solution. The student cannot see the score.
First reason privately about the mistake and how to locate it. Use the reference score only to check
your own judgment privately. Then write a demonstration in exactly two parts.
1. In <student_thinking>...</student_thinking>, reason in the student's voice from the problem and
solution alone. Do not reveal the reference score or mention the teacher, a hint or a supplied answer.
2. After that block, give the feedback and score in the requested format.

{self.privileged()}"""


def split_data(data: bytes) -> tuple[list[Example], list[Example]]:
    """Use the first 300 published solutions and the following 500 as a disjoint holdout."""
    if hashlib.sha256(data).hexdigest() != DATA_SHA256:
        raise ValueError("Unexpected regression data digest")
    rows = [Example(r["id"], r["problem"], r["solution"], r["score"]) for r in json.loads(data)]
    train, test = rows[:300], rows[300:800]
    assert len({x.id for x in train + test}) == 800
    assert not {x.problem for x in train}.intersection(x.problem for x in test)
    return train, test


def dataset() -> tuple[list[Example], list[Example]]:
    response = requests.get(DATA_URL, timeout=90)
    response.raise_for_status()
    return split_data(response.content)


def visible(text: str) -> str:
    """Ignore private thinking, including tags quoted inside it."""
    _, _, answer = text.rpartition(END_THINK)
    return "" if THINK in answer else answer.removesuffix(EOT)


def prediction(text: str, finish: str) -> float | None:
    """Read the first visible score. Invalid predictions count as zero in evaluation."""
    if finish != "stop":
        return None
    _, tag, rest = visible(text).partition("<score>")
    match = SCORE.match(rest)
    if not tag or not match:
        return None
    value = float(match[1])
    return value if 0 <= value <= 10 else None


@dataclass(frozen=True)
class Lesson:
    reasoning: str
    answer: str
    score: float

    def target(self) -> str:
        return f"{THINK}{self.reasoning}{END_THINK}{self.answer}{EOT}"


def lesson(text: str, finish: str, *, method: str = "teacher") -> Lesson | None:
    """Isolate a public demonstration before rendering the student's own thinking channel."""
    if method == "privileged":
        if text.count(THINK) != 1 or text.count(END_THINK) != 1:
            return None
        pre, _, rest = text.partition(THINK)
        reasoning, _, answer = rest.partition(END_THINK)
        if pre.strip() or not reasoning.strip() or "<|" in reasoning:
            return None
        text = f"<student_thinking>{reasoning}</student_thinking>{answer}"
    match = LESSON.fullmatch(visible(text))
    if not match or "<|" in match[0] or match[0].count("<student_thinking>") != 1:
        return None
    score = prediction(match[2], finish)
    if score is None or not match[1].strip() or "</student_thinking>" in match[1]:
        return None
    return Lesson(match[1].strip(), match[2], score)


def reachability(plain: list[float], privileged: list[float]) -> float:
    """Equation 2 over aligned reasoning log probabilities, excluding the final answer."""
    if len(plain) < WINDOW:
        raise ValueError("Need at least one full reasoning window")
    gaps = [b - a for a, b in zip(plain, privileged, strict=True)]
    if not all(map(math.isfinite, gaps)):
        raise ValueError("Nonfinite log probability gap")
    largest = max(sum(gaps[i : i + WINDOW]) for i in range(len(gaps) - WINDOW + 1)) / WINDOW
    return math.exp(-0.3 * min(10, max(0, largest)))


def metrics(gold: list[float], predicted: list[float | None]) -> dict[str, float]:
    """Compute population CCC and NMSE with every example in the denominator."""
    values = [0.0 if p is None else p for p in predicted]
    pairs = list(zip(gold, values, strict=True))
    x, y = fmean(gold), fmean(values)
    variance = pvariance(gold)
    covariance = fmean((a - x) * (b - y) for a, b in pairs)
    return {
        "ccc": 2 * covariance / (variance + pvariance(values) + (x - y) ** 2),
        "nmse": fmean((a - b) ** 2 for a, b in pairs) / variance,
        "invalid": predicted.count(None),
    }
