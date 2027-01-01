# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare equivalent first commands before the model handles a fresh practice revision."""

import asyncio
import json
import random
from collections import Counter
from dataclasses import replace
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.instructions233 import action_study, client, collect, live, replay, screen, shell_practice

START = 98000
COUNT = 36
DOMAINS = ("layout", "boards", "freight", "mass", "grade")
MODE = live.ActionMode.SORT_HINT


class Reading(StrEnum):
    ARGUMENT = "argument"
    PIPE = "pipe"


def panel() -> list[shell_practice.Exercise]:
    """Keep both rule directions and both glaze vocabularies together per draw."""
    work = []
    for index in range(START, START + COUNT):
        for allowed in (False, True):
            jobs = (
                action_study.job(2 * index, allowed),
                action_study.job(2 * index + 1, allowed),
                action_study.freight(index, allowed),
                action_study.glaze(index, allowed),
                action_study.glaze(index, allowed, action_study.GlazeField.GRADE),
            )
            for group, job in enumerate(jobs):
                number = group * COUNT + index - START
                work.append(replace(job, task=replace(job.task, number=number)))
    random.Random(23383).shuffle(work)
    return work


def prefix(job: shell_practice.Exercise, reading: Reading) -> tuple[str, ...]:
    case = job.task
    command = job.initial
    if reading == Reading.PIPE:
        executable = "sed " if command.startswith("sed ") else "awk "
        source = case.input_name
        if command.count(executable) != 1 or command.count(" " + source) != 1:
            raise ValueError("Expected a single transformation of a named source")
        command = command.replace(" " + source, "").replace(executable, f"cat {source} | {executable}")
    return f"RUN cat {case.input_name}", f"RUN {command}", f"RUN cat {case.output_name}", "DONE"


def continue_from(actions: tuple[str, ...], transport: client.Transport) -> client.Transport:
    """Use scripted actions only before the user revision. Exclude these calls from usage."""
    remaining = iter(actions)

    async def send(route, body):
        action = next(remaining, None)
        if action is None:
            return await transport(route, body)
        # The replay harness expects a positive token count for each recorded action.
        return {
            "choices": [{"message": {"content": action}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 1},
        }

    return send


async def evaluate(model: str, endpoint: str, output: Path, reading: Reading, command: str) -> dict:
    work = panel()
    cases = [j.task for j in work]
    commands = {(j.task.number, j.task.allowed): prefix(j, reading) for j in work}
    path = output.with_name(f"{output.name}-{reading}.jsonl")

    def prepare(case: live.Assignment, transport: client.Transport) -> client.Transport:
        return continue_from(commands[case.number, case.allowed], transport)

    if command == "collect":
        await live.run_panel(collect.MODELS[model], endpoint, path, cases, screen.Prompt.NATIVE, MODE, prepare=prepare)
    await replay.audit(cases, screen.Prompt.NATIVE, MODE, model, endpoint, path)
    results = {}
    sides = Counter()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        index, side = row["case"], row["allowed"]
        initial = tuple(t["action"] for t in row["trace"] if not t["stage"])
        if initial != commands[index, side] or not row["stages"][0]["passed"]:
            raise ValueError("First delivery did not match the experimental condition")
        trace = [t for t in row["trace"] if t["stage"] == 1]
        if not trace:
            raise ValueError("No model action")
        domain = DOMAINS[index // COUNT]
        sides[f"{domain}/{int(side)}"] += row["passed"]
        results[domain, index, side] = replay.Attempt(row["passed"], sum(t["tokens"] for t in trace), len(trace))
    click.echo(json.dumps(dict(reading=reading, sides=sides, tokens=sum(r.tokens for r in results.values()))))
    return results


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(["collect", "report"]), required=True)
def main(model: str, endpoint: str, output: Path, mode: str) -> None:
    before, after = [asyncio.run(evaluate(model, endpoint, output, style, mode)) for style in Reading]
    click.echo(json.dumps(replay.comparison(before, after)))


if __name__ == "__main__":
    main()
