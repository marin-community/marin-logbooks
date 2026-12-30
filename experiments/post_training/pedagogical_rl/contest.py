# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Pinned MATH training problems and the four held-out contests in Table 2a."""

import io
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pyarrow.parquet as pq
import requests
from verifyit.modes.extract import extract_boxed
from verifyit.modes.grade_math import grade_math_candidate
from verifyit.spec import MathProfile, MathSpec

from experiments.post_training.pedagogical_rl.regression import visible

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
class Problem:
    id: str
    problem: str
    answer: str

    def student(self) -> str:
        return self.problem + "\n\nSolve the problem and put your final answer inside \\boxed{}."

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
