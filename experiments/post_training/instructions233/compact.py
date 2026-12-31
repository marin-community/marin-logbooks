# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure the effect of removing acknowledgements from a backlog of user edits."""

import asyncio
import json
import random
from collections import Counter
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, collect, edits, paired, rank, reminder, screen

ACKNOWLEDGEMENTS = frozenset({"OK.", "Understood.", "Noted.", "I'll wait for the remaining edits."})


class Layout(StrEnum):
    COMPACT = "compact"
    REPEAT = "compact-repeat"


def compact(task: client.Task, layout: Layout) -> client.Task:
    """Join a sequence of acknowledged user turns when all intervening replies are empty of decisions."""
    policy, *history = task.messages
    if policy["role"] != "system" or any(m["role"] == "system" for m in history):
        raise ValueError("Expected exactly one initial system message")
    users = history[::2]
    replies = history[1::2]
    messages = task.messages
    if (
        replies
        and len(users) == len(replies) + 1
        and all(m["role"] == "user" and set(m) == {"role", "content"} for m in users)
        and all(
            m["role"] == "assistant" and set(m) == {"role", "content"} and m["content"] in ACKNOWLEDGEMENTS
            for m in replies
        )
    ):
        text = "\n\n".join(f"Message {i}\n{m['content']}" for i, m in enumerate(users, start=1))
        messages = (policy, dict(role="user", content=text))
    if layout == Layout.REPEAT:
        messages = (*messages, policy)
    return client.Task(f"{layout}/{task.id}", messages)


@click.command()
@click.argument("model", type=click.Choice(["snowball", *collect.CHECKPOINTS]))
@click.argument("endpoint")
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--baseline", type=(str, click.Path(path_type=Path, exists=True)), required=True)
@click.option("--mode", type=click.Choice(["collect", "report"]), required=True)
def main(model: str, endpoint: str, path: Path, baseline: tuple[str, Path], mode: str):
    reference = paired.panels("snowball", *baseline)["repeat"]
    orders = [t for t in screen.panel(40) if t.prompt == screen.Prompt.DECIDE]
    files = [e for e in edits.panel(16) if e.prompt == screen.Prompt.DECIDE]
    originals = [case.task for case in [*orders, *files]]
    tasks = [compact(t, layout) for layout in Layout for t in originals]
    random.Random(23335).shuffle(tasks)
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])
    if mode == "collect":
        asyncio.run(collect.collect(tasks, binding, endpoint, path, 64))
    rows = rank.answers(tasks, path, binding, endpoint)
    for layout in Layout:
        answers = {t.id: rows[f"{layout}/{t.id}"] for t in originals}
        panel = reminder.score(None, orders, files, answers)
        wins = Counter(rule for (_, rule, _), won in panel.joint.items() if won)
        click.echo(json.dumps(dict(layout=layout, passes=wins, **paired.comparison(reference, panel))))


if __name__ == "__main__":
    main()
