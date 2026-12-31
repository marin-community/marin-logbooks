# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Choose the release prompt using only the two completed development panels."""

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, collect, edits, screen


@dataclass(frozen=True)
class Score:
    orders: int
    edits: int
    order_pairs: int
    edit_pairs: int
    tokens: int

    @property
    def average(self) -> Fraction:
        return (Fraction(self.orders, self.order_pairs) + Fraction(self.edits, self.edit_pairs)) / 2


def select(scores: dict[screen.Prompt, Score]) -> screen.Prompt:
    """All prompts have equal generation counts. Use total tokens for an exact tie break."""
    return max(screen.CUES, key=lambda p: (scores[p].average, -scores[p].tokens))


def answers(
    tasks: list[client.Task],
    path: Path,
    binding: client.Binding,
    endpoint: str,
    *,
    budget: client.Budget = collect.BUDGET,
) -> dict:
    rows = client.load_rows(path, tasks, binding, budget, endpoint)
    if len(rows) != len(tasks):
        raise ValueError(f"Partial development panel at {path}")
    if any(value for row in rows.values() for k, value in row["flags"].items() if k.endswith("budget_exceeded")):
        raise ValueError("Invalid token budget")
    return rows


def scores(model: str, endpoint: str, orders: Path, changes: Path) -> dict[screen.Prompt, Score]:
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])
    trials = screen.panel(40)
    edits_panel = edits.panel(16)
    work = answers([t.task for t in trials], orders, binding, endpoint)
    files = answers([e.task for e in edits_panel], changes, binding, endpoint)
    return aggregate(trials, edits_panel, work, files)


def aggregate(
    trials: list[screen.Trial], edits_panel: list[edits.Edit], work: dict, files: dict
) -> dict[screen.Prompt, Score]:
    result = {}
    for prompt in screen.Prompt:
        order_pairs = defaultdict(dict)
        edit_pairs = defaultdict(dict)
        tokens = 0
        for trial in trials:
            if trial.prompt == prompt:
                row = work[trial.task.id]
                grade = screen.grade(trial, row["answer"], row["finish_reason"], row["flags"]["unclosed_think"])
                order_pairs[trial.skill, trial.pair][trial.changed] = grade.correct
                tokens += row["usage"]["completion_tokens"]
        for edit in edits_panel:
            if edit.prompt == prompt:
                row = files[edit.task.id]
                change = edits.grade(edit, row["answer"], row["finish_reason"], row["flags"]["unclosed_think"])
                edit_pairs[edit.rule, edit.number][edit.apply] = change.whole
                tokens += row["usage"]["completion_tokens"]
        result[prompt] = Score(
            sum(pair[True] and pair[False] for pair in order_pairs.values()),
            sum(pair[True] and pair[False] for pair in edit_pairs.values()),
            len(order_pairs),
            len(edit_pairs),
            tokens,
        )
    return result


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("orders", type=click.Path(path_type=Path, exists=True))
@click.argument("changes", type=click.Path(path_type=Path, exists=True))
def main(model: str, endpoint: str, orders: Path, changes: Path):
    report_scores(scores(model, endpoint, orders, changes))


def report_scores(table: dict[screen.Prompt, Score]) -> None:
    report = {p: dict(**asdict(s), average=float(s.average)) for p, s in table.items()}
    click.echo(json.dumps({"scores": report, "best_eligible": select(table)}, indent=2))


if __name__ == "__main__":
    main()
