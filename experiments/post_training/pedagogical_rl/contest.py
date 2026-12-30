# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Pinned MATH training problems and the four held-out contests in Table 2a."""

import io
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import fsspec
import pyarrow.parquet as pq
import requests
from verifyit.modes.extract import extract_boxed
from verifyit.modes.grade_math import grade_math_candidate
from verifyit.spec import MathProfile, MathSpec

from experiments.post_training.pedagogical_rl.regression import END_THINK, EOT, THINK, visible

TRAIN_REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
TOPICS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
TRAIN_FILE = "train-00000-of-00001.parquet"
CONTESTS = {
    "aime_2025": ("MathArena/aime_2025", "c94da77eb22bbd6439e62a323bec18493a421302", TRAIN_FILE, 30),
    "beyond": ("ByteDance-Seed/BeyondAIME", "c705198ae1043810b1e1693bd879250b51a7a523", "test.parquet", 100),
    "feb": ("MathArena/hmmt_feb_2025", "6fdc4277120810ff75aa22d2d5489b91f7a262a1", TRAIN_FILE, 30),
    "nov": ("MathArena/hmmt_nov_2025", "118dbfb45c4c9467c672268ed55166642897aa46", TRAIN_FILE, 30),
}
MAX_TOKENS = 16384


@dataclass(frozen=True)
class MathLesson:
    reasoning: str
    answer: str

    def target(self) -> str:
        return f"{THINK}{self.reasoning}{END_THINK}\\boxed{{{self.answer}}}{EOT}"


@dataclass(frozen=True)
class Problem:
    id: str
    problem: str
    answer: str

    def student(self) -> str:
        return self.problem + "\n\nSolve the problem and put your final answer inside \\boxed{}."

    def teacher(self) -> str:
        return f"""Teach a student how to solve the problem. The student cannot see the final answer.
First work privately to justify the answer and find a path a student could follow.
Next write exactly two parts. In <student_thinking>...</student_thinking> reason in the
student's voice, deriving the result without referring to the teacher or any supplied answer.
After the block write #### followed only by the final answer.

Problem:
{self.problem}

The correct final answer is {self.answer}."""

    def lesson(self, text: str, finish: str) -> MathLesson | None:
        match = re.fullmatch(
            r"\s*<student_thinking>(.+?)</student_thinking>\s*####\s*([^\n]+?)\s*", visible(text), re.DOTALL
        )
        if finish != "stop" or not match or "<|" in match[0] or match[0].count("student_thinking") != 2:
            return None
        reasoning, answer = (x.strip() for x in match.groups())
        if not reasoning or not answer:
            return None
        return MathLesson(reasoning, extract_boxed(answer) or answer)

    def correct(self, text: str, finish: str) -> bool:
        candidate = extract_boxed(visible(text))
        if finish != "stop" or not candidate:
            return False
        spec = MathSpec(self.answer, profile=MathProfile.BOXED)
        return grade_math_candidate(spec, candidate).reward == 1


def read_rows(repo: str, revision: str, path: str) -> list[dict]:
    response = requests.get(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}", timeout=90)
    response.raise_for_status()
    return pq.read_table(io.BytesIO(response.content)).to_pylist()


def contest(name: str) -> list[Problem]:
    repo, revision, file, count = CONTESTS[name]
    rows = read_rows(repo, revision, f"data/{file}")
    assert len(rows) == count
    return [Problem(f"{name}-{i}", row["problem"], str(row["answer"])) for i, row in enumerate(rows)]


def topic_training(topic: str) -> list[Problem]:
    rows = read_rows("EleutherAI/hendrycks_math", TRAIN_REVISION, f"{topic}/{TRAIN_FILE}")
    problems = []
    for i, row in enumerate(rows):
        answer = extract_boxed(row["solution"])
        if answer and row["level"] == "Level 5" and "[asy]" not in row["problem"]:
            problems.append(Problem(f"{topic}-{i}", row["problem"], answer))
    return problems


def problems() -> tuple[list[Problem], list[Problem]]:
    with ThreadPoolExecutor(max_workers=6) as pool:
        test = [p for rows in pool.map(contest, CONTESTS) for p in rows]
        train = [p for rows in pool.map(topic_training, TOPICS) for p in rows]
    unique = {p.problem: p for p in train}
    assert not unique.keys() & {p.problem for p in test}
    return random.Random(224).sample(list(unique.values()), 512), test


def unsolved(screen: str) -> list[Problem]:
    """Reconstruct the predeclared set of problems missed on every attempt."""
    fs, path = fsspec.core.url_to_fs(screen)
    manifest = json.loads(fs.cat_file(f"{path}/complete.json"))
    if manifest["split"] != "train" or manifest["draws"] != 8:
        raise ValueError("Expected training screen with eight draws per question")
    train, _ = problems()
    scores = json.loads(fs.cat_file(f"{path}/scores.json"))
    if set(scores) != {x.id for x in train}:
        raise ValueError("Screening set differs from training data")
    retained = []
    for index, problem in enumerate(train):
        samples = scores[problem.id]
        seed = manifest["seed"] + index * 8
        if sorted(r["seed"] for r in samples) != list(range(seed, seed + 8)):
            raise ValueError(f"Missing or repeated draws for {problem.id}")
        if not any(r["correct"] for r in samples):
            retained.append(problem)
    if not retained:
        raise ValueError("No hard problems")
    return retained[:300]
