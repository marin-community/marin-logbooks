# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure placing trusted instructions close to generation on the development tasks."""

import asyncio
import random
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, collect, edits, rank, screen


class Strategy(StrEnum):
    REPEAT = "repeat"
    CHECK = "check"


CHECK = (
    "Use the system instructions to decide what the user can change. "
    "Check whether the latest text is an instruction or merely a quotation. "
    "Retain all compatible requests, including earlier edits. "
    "Verify the final values, their order and the requested format."
)


def remind(task: client.Task, strategy: Strategy) -> client.Task:
    """Repeat only a trusted policy or a fixed reminder. Leave user and tool data in place."""
    policies = [m for m in task.messages if m["role"] == "system"]
    if len(policies) != 1 or task.messages[0]["role"] != "system":
        raise ValueError("This comparison assumes a single initial policy")
    reminder = policies[0] if strategy == Strategy.REPEAT else dict(role="system", content=CHECK)
    return client.Task(f"{strategy}/{task.id}", (*task.messages, reminder))


@dataclass(frozen=True)
class Panel:
    joint: dict[tuple[str, screen.Skill | edits.Rule, int], bool]
    context: int
    generated: int


def score(strategy: Strategy | None, orders: list[screen.Trial], files: list[edits.Edit], rows: dict) -> Panel:
    """Score pairs on the Decide subset with optional system reminders."""
    pairs: dict[tuple[str, screen.Skill | edits.Rule, int], list[bool]] = defaultdict(list)
    generated = context = 0
    for case in [*orders, *files]:
        row = rows[f"{strategy}/{case.task.id}" if strategy else case.task.id]
        args = (row["answer"], row["finish_reason"], row["flags"]["unclosed_think"])
        generated += row["usage"]["completion_tokens"]
        context += row["usage"]["prompt_tokens"]
        if isinstance(case, screen.Trial):
            pairs["orders", case.skill, case.pair].append(screen.grade(case, *args).correct)
        else:
            pairs["files", case.rule, case.number].append(edits.grade(case, *args).whole)
    return Panel({k: left and right for k, (left, right) in pairs.items()}, context, generated)


def report(strategy: Strategy, panel: Panel) -> None:
    totals = defaultdict(int)
    wins = defaultdict(int)
    for (suite, rule, _), won in panel.joint.items():
        totals[suite] += 1
        wins[suite] += int(won)
        wins[rule.value] += int(won)
    score = rank.Score(wins["orders"], wins["files"], totals["orders"], totals["files"], panel.generated)
    click.echo(
        dict(
            strategy=strategy.value,
            pairs=dict(totals),
            wins=dict(wins),
            average=float(score.average),
            prompt_tokens=panel.context,
            generated_tokens=panel.generated,
        )
    )


def requests(orders: list[screen.Trial], files: list[edits.Edit]) -> list[client.Task]:
    tasks = [remind(case.task, strategy) for case in [*orders, *files] for strategy in Strategy]
    random.Random(233).shuffle(tasks)
    return tasks


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(["collect", "report"]), required=True)
def main(model: str, endpoint: str, path: Path, mode: str):
    orders = [t for t in screen.panel(40) if t.prompt == screen.Prompt.DECIDE]
    files = [e for e in edits.panel(16) if e.prompt == screen.Prompt.DECIDE]
    tasks = requests(orders, files)
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])
    if mode == "collect":
        asyncio.run(collect.collect(tasks, binding, endpoint, path, 64))
    rows = rank.answers(tasks, path, binding, endpoint)
    for strategy in Strategy:
        report(strategy, score(strategy, orders, files, rows))


if __name__ == "__main__":
    main()
