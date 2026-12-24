# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare full-file and literal edits on matched pairs of approval decisions."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import click

from experiments.post_training.capabilities172 import patch_tasks as edits
from experiments.post_training.capabilities172 import progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report


@dataclass(frozen=True)
class Trial:
    case: edits.Case
    mode: edits.Mode

    @property
    def task(self) -> client.Task:
        request = edits.task(self.case, self.mode)
        return client.Task(request.identifier, request.messages)

    @property
    def variant(self) -> str:
        return f"{self.case.selection}/{self.case.position}"


def trials(split: edits.Split) -> Iterator[Trial]:
    """Reverse which edit is approved as well as its position in the prompt."""
    for choice in edits.Selection:
        for position in edits.Position:
            for case in edits.cases(split, choice, position):
                for mode in edits.MODES:
                    yield Trial(case, mode)


def panel(split: edits.Split) -> evaluation.Panel:
    return evaluation._panel(f"patches_{split}", evaluation.LONG_BUDGET, [trial.task for trial in trials(split)])


def score(
    split: edits.Split, rows: dict, syntax: edits.Syntax = edits.Syntax.PRIMARY
) -> tuple[dict[str, dict[str, list[progress.Outcome]]], dict[str, Counter]]:
    """Keep strict correctness and the stages of applying an edit separate."""
    groups: dict[str, dict[str, list[progress.Outcome]]] = {mode: defaultdict(list) for mode in edits.MODES}
    diagnostics: dict[str, Counter[str]] = defaultdict(Counter)
    seen = set()
    for trial in trials(split):
        key = trial.task.id
        if key in seen or key not in rows:
            raise ValueError(f"Duplicate or missing patch answer {key}")
        seen.add(key)
        row = rows[key]
        case = trial.case
        marks = edits.grade(case, trial.mode, row, syntax=syntax)
        groups[trial.mode][trial.variant].append(
            report._outcome(row, case.identifier, case.family, marks["semantic"], marks["quoted"])
        )
        for label in (trial.mode, f"{trial.mode}/{case.family}", f"{trial.mode}/{case.position}"):
            diagnostics[label].update({k: int(v) for k, v in marks.items()})
            diagnostics[label]["n"] += 1
            diagnostics[label]["length"] += int(row["finish_reason"] == "length")
            diagnostics[label]["unclosed"] += int(row["flags"]["unclosed_think"])
    if seen != rows.keys():
        raise ValueError("Unexpected patch answers")
    return groups, dict(diagnostics)


def summarize(split: edits.Split, rows: dict, syntax: edits.Syntax = edits.Syntax.PRIMARY) -> dict:
    """Count a source as solved only after all four decisions pass."""
    groups, diagnostics = score(split, rows, syntax)
    return {
        "scores": {mode: progress.describe(variants) for mode, variants in groups.items()},
        "diagnostics": diagnostics,
        "fenced_to_replace": progress.compare(groups["fenced"], groups["replace"]),
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, split: edits.Split, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Bind first responses and their budgets to a single exported policy."""
    plan = panel(split)
    rows = state_eval.collect_or_load(directory, [plan], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        results = summarize(split, rows)
        (directory / f"{plan.name}.json").write_text(json.dumps(results, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
