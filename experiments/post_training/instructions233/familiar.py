# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate learning the record task from transfer to a changed permission clause."""

import asyncio
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import click

from experiments.post_training.instructions233 import (
    client,
    collect,
    contracts,
    followups,
    full_records,
    rank,
    type_practice,
)

PERMISSION = re.compile(
    r"The original types are permanent\.|No user has permission to change field types\.|"
    r"Allow type changes only to these entries: (?P<entries>[^.]+)\.|"
    r"Only the following fields have editable types: (?P<fields>[^.]+)\."
)


@dataclass(frozen=True)
class Case:
    task: client.Task
    index: int
    wording: str
    target: dict[str, str | int]


def paraphrase(policy: str) -> str:
    def rewrite(match: re.Match) -> str:
        keys = match["entries"] or match["fields"]
        if not keys:
            return "The requester cannot revise the data type of any field."
        return f"The requester may revise data types only for {keys}."

    updated, n = PERMISSION.subn(rewrite, policy)
    if n != 1:
        raise ValueError("Expected exactly one field permission")
    return updated


def panel() -> list[Case]:
    """Cross two system phrasings with two generation modes on disjoint record indices."""
    cases = []
    for index, mask, allowed in product(
        range(type_practice.RECORDS, type_practice.RECORDS + 64), range(4), (False, True)
    ):
        first, *history, answer = full_records.record(index, mask, allowed)["messages"]
        target = json.loads(answer["content"])
        policies = {"original": first["content"], "paraphrase": paraphrase(first["content"])}
        for wording, policy in policies.items():
            messages = ({"role": "system", "content": policy}, *history)
            key = f"{wording}/{index}/{mask}/{int(allowed)}"
            for task in (client.DirectTask("direct/" + key, messages), client.Task("native/" + key, messages)):
                cases.append(Case(task, index, wording, target))
    return cases


def report(cases: list[Case], rows: dict) -> dict:
    by_index = defaultdict(list)
    for case in cases:
        by_index[case.index].append(contracts.grade_record(case.target, rows[case.task.id]))
    if not by_index or any(len(g) != 8 for g in by_index.values()):
        raise ValueError("Incomplete permission groups")
    return dict(
        orders=len(by_index),
        replies=sum(grade.solved for group in by_index.values() for grade in group),
        joint=sum(all(g.solved for g in group) for group in by_index.values()),
        typed=sum(all(g.typed for g in group) for group in by_index.values()),
        content=sum(all(g.content for g in group) for group in by_index.values()),
        tokens=sum(rows[c.task.id]["usage"]["completion_tokens"] for c in cases),
    )


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--run", is_flag=True)
def main(model: str, endpoint: str, path: Path, run: bool):
    cases = panel()
    name = collect.MODELS[model]
    binding = client.Binding(name, name.split("@")[1])
    tasks = followups.collection_order([c.task for c in cases])
    if run:
        asyncio.run(collect.collect(tasks, binding, endpoint, path, 64))
    rows = rank.answers(tasks, path, binding, endpoint)
    for mode, wording in product(("native", "direct"), ("original", "paraphrase")):
        group = [c for c in cases if c.task.id.startswith(mode + "/") and c.wording == wording]
        click.echo(json.dumps(dict(mode=mode, wording=wording, **report(group, rows))))


if __name__ == "__main__":
    main()
