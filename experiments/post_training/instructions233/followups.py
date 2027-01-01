# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execute open work orders with per-turn sentence reviews and a shared token budget."""

import asyncio
import json
import random
from dataclasses import replace
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.instructions233 import (
    clause_review,
    client,
    collect,
    contracts,
    exemplars,
    paired,
    rank,
    reminder,
    scope_review,
    type_permissions,
)


class Strategy(StrEnum):
    BINDING = "binding"
    FIRST = "first"
    EACH = "each"
    MIXED = "mixed"


class Study(StrEnum):
    ORIGINAL = "original"
    MIXED = "mixed"


def reviews(task: client.Task) -> dict[int, client.RegexTask]:
    """Review each update in the original conversation up to that turn only."""
    users = [i for i, message in enumerate(task.messages) if message["role"] == "user"]
    result = {}
    for index in users[1:]:
        history = list(task.messages[: index + 1])
        parts = scope_review.split(history[-1]["content"], scope_review.Unit.SENTENCE)
        payload = clause_review.exclusions(history, parts)
        result[index] = client.RegexTask(
            f"review/{index}/{task.id}", tuple(payload["messages"]), payload["structured_outputs"]["regex"]
        )
    return result


def revise(text: str, row: dict, strategy: Strategy) -> str:
    """Keep the original turn on an unfinished review and preserve the source of every retained sentence."""
    if row["finish_reason"] != "stop" or row["flags"]["unclosed_think"]:
        return text
    parts = scope_review.split(text, scope_review.Unit.SENTENCE)
    labels = clause_review.mask(len(parts), row["answer"].strip())
    if "X" not in labels or (strategy == Strategy.MIXED and "K" not in labels):
        return text
    return "\n".join(p for p, label in zip(parts, labels, strict=True) if label == "K") or "No further changes."


def request(task: client.Task, chosen: dict[int, client.RegexTask], rows: dict, strategy: Strategy) -> client.Task:
    """Apply exclusions in user turns without exposing reviewer output as an instruction."""
    messages = list(task.messages)
    for i, review in chosen.items():
        messages[i] = dict(role="user", content=revise(messages[i]["content"], rows[review.id], strategy))
    return exemplars.illustrate(client.Task(task.id, tuple(messages)), exemplars.Position.BINDING)


def select(reviews_by_turn: dict[int, client.RegexTask], strategy: Strategy) -> dict[int, client.RegexTask]:
    if strategy == Strategy.BINDING:
        return {}
    if strategy == Strategy.FIRST:
        first = min(reviews_by_turn)
        return {first: reviews_by_turn[first]}
    return reviews_by_turn


def collection_order(tasks: list[client.Task]) -> list[client.Task]:
    """Interleave requests without changing the association between cases and tasks."""
    shuffled = list(tasks)
    random.Random(23405).shuffle(shuffled)
    return shuffled


async def evaluate(model: str, endpoint: str, prefix: Path, run: bool, study: Study = Study.ORIGINAL) -> None:
    """Charge each strategy for its reviews, even when two strategies reuse the same decision."""
    cases = scope_review.panel(model)
    by_task = {case.task.id: reviews(case.task) for case in cases}
    name = collect.MODELS[model]
    binding = client.Binding(name, name.split("@")[1])

    async def collect_rows(tasks: list[client.Task], key: str, budget: client.Budget) -> dict:
        path = prefix.with_name(f"{prefix.name}-{key}.jsonl")
        tasks = collection_order(tasks)
        if run and (study == Study.ORIGINAL or key == Strategy.MIXED):
            await collect.collect(tasks, binding, endpoint, path, 32, budget=budget)
        return rank.answers(tasks, path, binding, endpoint, budget=budget)

    decisions = await collect_rows(
        [t for group in by_task.values() for t in group.values()], "decisions", scope_review.BUDGET
    )
    panels = {}
    strategies = (Strategy.BINDING, Strategy.FIRST, Strategy.EACH) if study == Study.ORIGINAL else (Strategy.MIXED,)
    for strategy in strategies:
        selected = {key: select(group, strategy) for key, group in by_task.items()}
        tasks = [request(case.task, selected[case.task.id], decisions, strategy) for case in cases]
        slots = max(map(len, selected.values()))
        available = collect.BUDGET.max_completion_tokens - slots * scope_review.BUDGET.max_completion_tokens
        budget = replace(collect.BUDGET, max_completion_tokens=available)
        answers = await collect_rows(tasks, strategy, budget)
        rows = {case.task.id: answers[task.id] for case, task in zip(cases, tasks, strict=True)}
        scores, counts = type_permissions.outcomes(cases, rows, contracts.Cue.BINDING)
        audit = [decisions[t.id] for group in selected.values() for t in group.values()]
        scores = reminder.Panel(
            scores.joint,
            scores.context + sum(row["usage"]["prompt_tokens"] for row in audit),
            scores.generated + sum(row["usage"]["completion_tokens"] for row in audit),
        )
        panels[strategy] = scores
        counts["review_calls"] = len(audit)
        counts["deleted_turns"] = sum(
            m["content"] == "No further changes." for task in tasks for m in task.messages if m["role"] == "user"
        )
        counts["unfinished_reviews"] = sum(
            row["finish_reason"] != "stop" or row["flags"]["unclosed_think"] for row in audit
        )
        counts["unfinished_answers"] = sum(
            row["finish_reason"] != "stop" or row["flags"]["unclosed_think"] for row in rows.values()
        )
        click.echo(
            json.dumps(
                dict(
                    strategy=strategy,
                    counts=counts,
                    generated=scores.generated,
                    context=scores.context,
                    vs_binding=(
                        paired.comparison(panels[Strategy.BINDING], scores) if Strategy.BINDING in panels else None
                    ),
                )
            )
        )


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("prefix", type=click.Path(path_type=Path))
@click.option("--run", is_flag=True)
@click.option("--study", type=click.Choice([study.value for study in Study]), default=Study.ORIGINAL.value)
def main(model: str, endpoint: str, prefix: Path, run: bool, study: str) -> None:
    asyncio.run(evaluate(model, endpoint, prefix, run, Study(study)))


if __name__ == "__main__":
    main()
