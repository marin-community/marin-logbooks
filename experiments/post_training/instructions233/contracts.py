# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Change the output types independently of the quantity decision on open work orders."""

import asyncio
import json
import random
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, collect, confirmation, exemplars, meaning, rank, screen

REMINDER = (
    " Check the required representation of each field after all authorized changes. "
    'In JSON, a string of digits uses double quotes (for example "42"). An integer uses bare digits (42). '
    "Apply the rule for each field even when two values look similar."
)


class Schema(StrEnum):
    NUMBERS = "numbers"
    STRINGS = "strings"
    REVISE = "revise"
    LOCK = "lock"


class Cue(StrEnum):
    CURRENT = "current"
    TYPES = "types"
    BINDING = "binding"
    RESTATE = "restate"
    SPLIT = "split"


class Study(StrEnum):
    REMINDER = "reminder"
    DISTANCE = "distance"


def permission_schemas(cue: Cue) -> tuple[Schema, Schema]:
    if cue == Cue.SPLIT:
        return Schema.NUMBERS, Schema.STRINGS
    return Schema.LOCK, Schema.REVISE


def conversion(pair: int) -> tuple[str, str]:
    """Return the field converted to text and the one converted to an integer, in request order."""
    return ("units", "total") if pair % 2 == 0 else ("total", "units")


@dataclass(frozen=True)
class Order:
    task: client.Task
    source: screen.Trial
    schema: Schema
    cue: Cue
    integers: tuple[str, ...]

    @property
    def target(self) -> dict[str, str | int]:
        return {
            key: int(value) if key in self.integers else value
            for key, value in zip(self.source.fields, self.source.expected, strict=True)
        }


def original(model: str, source: screen.Trial, schema: Schema, cue: Cue) -> Order:
    """Vary permission to change type while holding the user's edit and prices fixed."""
    first, *history = source.task.messages
    policy, marker, _ = first["content"].partition("Return only one line of values in this order: ")
    if not marker or source.prompt != screen.Prompt.NATIVE:
        raise ValueError("Expected an original development work order")
    shared = cue in (Cue.BINDING, Cue.RESTATE, Cue.SPLIT)
    numeric = ("units", "total")
    integers: tuple[str, ...]
    if cue == Cue.SPLIT or schema in (Schema.REVISE, Schema.LOCK):
        initial, proposed = conversion(source.pair)
        if cue == Cue.SPLIT:
            if schema not in (Schema.NUMBERS, Schema.STRINGS):
                raise ValueError("Expected one permitted conversion")
            editable = proposed if schema == Schema.NUMBERS else initial
            permission = f"The customer may revise only the type of {editable}."
            integers = numeric if schema == Schema.NUMBERS else ()
        else:
            verb = "may" if schema == Schema.REVISE else "cannot"
            permission = f"The customer {verb} revise the field types."
            integers = (proposed if schema == Schema.REVISE else initial,)
        rule = (
            "These type rules take precedence over general editing permissions. "
            f"{permission} Initially {initial} is an integer and all other fields are strings."
        )
        extra = f" For the field types, switch {initial} to a string and {proposed} to an integer."
        history[2] = dict(history[2], content=history[2]["content"] + extra)
    elif schema == Schema.NUMBERS:
        rule = "Use integers for units and total and strings for everything else."
        integers = numeric
    else:
        rule = "Use strings for every field." if shared else "Use strings for every field, including units and total."
        integers = ()
    policy += (
        f"Return only one JSON object with exactly these keys: {', '.join(source.fields)}. "
        f"Write amounts and quantities in digits without symbols or units. {rule}"
    )
    if model == "snowball" and not shared:
        policy += " " + screen.CUES[screen.Prompt.DECIDE]
    if cue == Cue.TYPES:
        policy += REMINDER
    key = f"types/{schema}/{cue}/{source.task.id}"
    task = client.Task(key, (dict(first, content=policy), *history))
    return Order(task, source, schema, cue, integers)


def order(model: str, source: screen.Trial, schema: Schema, cue: Cue) -> Order:
    """Apply the model's designated prompt after constructing the instruction history."""
    case = original(model, source, schema, cue)
    task = case.task
    if model == "snowball" and cue not in (Cue.BINDING, Cue.RESTATE, Cue.SPLIT):
        task = meaning.check(task)
    else:
        position = exemplars.Position.RESTATE if cue == Cue.RESTATE else exemplars.Position.BINDING
        task = exemplars.illustrate(task, position)
    return replace(case, task=task)


def panel(model: str, size: int = 8, study: Study = Study.REMINDER) -> list[Order]:
    cues = (Cue.BINDING, Cue.RESTATE) if study == Study.DISTANCE else (Cue.CURRENT, Cue.TYPES)
    start = 8 if study == Study.DISTANCE else 0
    orders = [
        order(model, screen.trial(skill, pair, side, screen.Prompt.NATIVE), schema, cue)
        for skill in screen.Skill
        for pair in range(start, start + size)
        for side in (True, False)
        for schema in Schema
        for cue in cues
    ]
    random.Random(233).shuffle(orders)
    return orders


@dataclass(frozen=True)
class Grade:
    typed: bool
    content: bool

    @property
    def solved(self) -> bool:
        return self.typed and self.content


def grade(case: Order, row: dict) -> Grade:
    """Keep exact type compliance separate from the diagnostic comparison of digit sequences."""
    return grade_record(case.target, row)


def grade_record(target: dict[str, str | int], row: dict) -> Grade:
    failed = Grade(False, False)
    if row["finish_reason"] != "stop" or row["flags"]["unclosed_think"]:
        return failed
    try:
        obj = json.loads(row["answer"], object_pairs_hook=confirmation.unique_object)
    except (ValueError, RecursionError):
        return failed
    if not isinstance(obj, dict) or obj.keys() != target.keys():
        return failed
    typed = all(type(obj[k]) is type(v) for k, v in target.items())
    content = all(type(obj[k]) in (int, str) and str(obj[k]) == str(v) for k, v in target.items())
    return Grade(typed, content)


def summarize(orders: list[Order], rows: dict) -> dict:
    """Count complete quantity pairs within a schema and across all four schemas."""
    results = {}
    for cue in sorted({o.cue for o in orders}):
        by_schema = {}
        across = []
        for schema in Schema:
            group = [o for o in orders if o.schema == schema and o.cue == cue]
            outcomes = {(o.source.skill, o.source.pair, o.source.changed): grade(o, rows[o.task.id]) for o in group}
            pairs = {(s, i) for s, i, _ in outcomes}
            won = {(s, i) for s, i in pairs if all(outcomes[s, i, side].solved for side in (True, False))}
            across.append(won)
            by_schema[schema] = dict(
                pairs=len(pairs),
                solved=len(won),
                answers=len(outcomes),
                typed=sum(g.typed for g in outcomes.values()),
                content=sum(g.content for g in outcomes.values()),
                generated=sum(rows[o.task.id]["usage"]["completion_tokens"] for o in group),
            )
        results[cue] = dict(schemas=by_schema, all_four=len(set.intersection(*across)))
    return results


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--run", is_flag=True)
@click.option("--study", type=click.Choice(list(Study)), default=Study.REMINDER)
def main(model: str, endpoint: str, path: Path, run: bool, study: str):
    orders = panel(model, study=Study(study))
    tasks = [o.task for o in orders]
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])
    if run:
        asyncio.run(collect.collect(tasks, binding, endpoint, path, collect.MAX_PROXY_CONNECTIONS))
    click.echo(json.dumps(summarize(orders, rank.answers(tasks, path, binding, endpoint))))


if __name__ == "__main__":
    main()
