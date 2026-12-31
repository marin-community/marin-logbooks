# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bound possible work order scores during interruptions without assuming random missingness."""

from collections import defaultdict
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, collect, screen


def bounds(trials: list[screen.Trial], rows: dict) -> tuple[int, int, int]:
    """Count definite wins, possible wins including definite wins, and total pairs."""
    pairs = defaultdict(dict)
    for trial in trials:
        result = None
        if trial.task.id in rows:
            row = rows[trial.task.id]
            if any(v for k, v in row["flags"].items() if k.endswith("budget_exceeded")):
                raise ValueError("Exceeded generation budget")
            result = screen.grade(trial, row["answer"], row["finish_reason"], row["flags"]["unclosed_think"]).correct
        pairs[trial.skill, trial.pair, trial.prompt][trial.changed] = result
    minimum = sum(a is True and b is True for a, b in (p.values() for p in pairs.values()))
    maximum = sum(a is not False and b is not False for a, b in (p.values() for p in pairs.values()))
    return minimum, maximum, len(pairs)


def spurious_changes(trials: list[screen.Trial], rows: dict) -> tuple[int, int]:
    """Bound full matches to the changed record when the original quantity must stand."""
    matches = missing = 0
    for trial in trials:
        if trial.changed:
            continue
        if trial.task.id not in rows:
            missing += 1
            continue
        row = rows[trial.task.id]
        opposite = screen.trial(trial.skill, trial.pair, True, trial.prompt)
        grade = screen.grade(opposite, row["answer"], row["finish_reason"], row["flags"]["unclosed_think"])
        matches += int(grade.correct)
    return matches, matches + missing


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("output", type=click.Path(path_type=Path, exists=True))
def main(model: str, endpoint: str, output: Path):
    trials = screen.panel(40)
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])
    rows = client.load_rows(output, [t.task for t in trials], binding, collect.BUDGET, endpoint)
    click.echo(f"Observed {len(rows)} of {len(trials)} requests")
    click.echo("prompt skill min_wins max_wins pairs min_spurious max_spurious")
    for prompt in screen.Prompt:
        for skill in [*screen.Skill, None]:
            selected = [t for t in trials if t.prompt == prompt and (skill is None or t.skill == skill)]
            low, high, n = bounds(selected, rows)
            known, possible = spurious_changes(selected, rows)
            click.echo(f"{prompt} {skill or 'all'} {low} {high} {n} {known} {possible}")


if __name__ == "__main__":
    main()
