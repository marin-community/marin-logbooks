# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure strict instruction following and arithmetic under the same native chat budget."""

import asyncio
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import click
import pyarrow.parquet as pq
from taskcompendium.importers.evalchemy.scorers.harness_generation import grade_harness_generation_candidate
from taskcompendium.importers.evalchemy.scorers.instruction_spec import InstructionProfile, InstructionSpec
from taskcompendium.importers.evalchemy.scorers.instructions import (
    grade_source_instructions,
    validate_source_instructions,
)
from verifyit.spec import Constraint

from experiments.post_training.instructions233 import client, collect

# The two instruction sources match experiments/evaluation/benchmarks/instruction_following.py.
# GSM8K uses the main test split at 740312add88f781978c0658806c59bc2815b9866, as in #172.
DIGESTS = {
    "ifeval.jsonl": "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2",
    "ifbench.parquet": "80037e4d99c39a55c1e2e7d5a863d8d9edeb5ebe136ba8c1e849f8c015027c6a",
    "gsm8k.parquet": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
}


@dataclass(frozen=True)
class Case:
    task: client.Task
    suite: str
    expected: InstructionSpec | str

    def correct(self, row: dict) -> bool:
        return (
            row["finish_reason"] == "stop"
            and not row["flags"]["unclosed_think"]
            and bool(row["answer"].strip())
            and self.passed(row["answer"])
        )

    def passed(self, answer: str) -> bool:
        if isinstance(self.expected, str):
            outcome = grade_harness_generation_candidate(
                "gsm8k", ((self.expected,),), answer, self.task.messages[0]["content"]
            )
        else:
            outcome = grade_source_instructions(self.expected, answer)
        return outcome.reward == 1


def instruction_spec(row: dict, question: str, profile: InstructionProfile) -> InstructionSpec:
    constraints = tuple(
        Constraint(key, {k: v for k, v in params.items() if v is not None})
        for key, params in zip(row["instruction_id_list"], row["kwargs"], strict=True)
    )
    expected = InstructionSpec(constraints, profile, question)
    validate_source_instructions(expected)
    return expected


def panel(directory: Path) -> list[Case]:
    cases = []
    for name, digest in DIGESTS.items():
        path = directory / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected data at {name}")
        suite = path.stem
        rows = (
            [json.loads(line) for line in path.read_text().splitlines()]
            if path.suffix == ".jsonl"
            else pq.read_table(path).to_pylist()
        )
        for i, row in enumerate(rows):
            expected: InstructionSpec | str
            if suite == "gsm8k":
                question = row["question"]
                _, marker, value = row["answer"].rpartition("####")
                if not marker or not value.strip():
                    raise ValueError(f"Missing GSM8K answer at {i}")
                expected = value.strip()
            else:
                question = row["prompt"]
                profile = InstructionProfile.HARNESS if suite == "ifeval" else InstructionProfile.IFBENCH
                expected = instruction_spec(row, question, profile)
            task = client.Task(f"{suite}/{i}", ({"role": "user", "content": question},))
            cases.append(Case(task, suite, expected))
    return cases


def summarize(cases: list[Case], rows: dict) -> dict:
    if len(rows) != len(cases):
        raise ValueError("Incomplete general evaluation")
    results = {}
    for suite in sorted({c.suite for c in cases}):
        tokens = []
        passed = unfinished = 0
        for case in cases:
            if case.suite != suite:
                continue
            row = rows[case.task.id]
            if any(v for k, v in row["flags"].items() if k.endswith("budget_exceeded")):
                raise ValueError("Invalid budget")
            tokens.append(row["usage"]["completion_tokens"])
            if row["finish_reason"] != "stop" or row["flags"]["unclosed_think"]:
                unfinished += 1
            elif case.correct(row):
                passed += 1
        results[suite] = dict(
            count=len(tokens),
            passed=passed,
            accuracy=passed / len(tokens),
            unfinished=unfinished,
            mean_tokens=mean(tokens),
        )
    return results


@click.command()
@click.argument("directory", type=click.Path(path_type=Path, exists=True))
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(["audit", "collect", "report"]), required=True)
def main(directory: Path, model: str, endpoint: str, output: Path, mode: str):
    cases = panel(directory)
    if mode == "audit":
        for case in cases:
            if isinstance(case.expected, str):
                if not case.passed(case.expected):
                    raise ValueError(f"Incorrect numeric reference at {case.task.id}")
            else:
                case.passed("Testing the grading environment with a short response.")
        click.echo(f"Checked {len(cases)} source rows")
        return
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])
    tasks = [c.task for c in cases]
    if mode == "collect":
        rows = asyncio.run(collect.collect(tasks, binding, endpoint, output, 64))
    else:
        rows = client.load_rows(output, tasks, binding, collect.BUDGET, endpoint)
    click.echo(json.dumps(summarize(cases, rows), indent=2))


if __name__ == "__main__":
    main()
