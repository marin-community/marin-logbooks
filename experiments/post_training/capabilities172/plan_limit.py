# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test planning transfer at two completion limits with matched problems and display orders."""

import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import mechanisms, packing, planning, progress, state_eval, state_tasks
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

SEED = 172_821_928
PER_LEVEL = 32
VARIANTS = ("direct", "revised")
LIMITS = {"original": evaluation.LONG_BUDGET, "extended": mechanisms.EXTENDED, "ordered": evaluation.LONG_BUDGET}


def cases() -> tuple[packing.Case, ...]:
    def signature(c: packing.Case) -> tuple:
        return tuple(sorted((a.cost, a.attendees) for a in c.activities))

    old = {
        signature(c)
        for c in (*packing.cases(), *packing.generate(state_tasks.LIBRARY_SEED, state_tasks.PER_LEVEL, "fresh-"))
    }
    fresh = packing.generate(SEED, PER_LEVEL, "duration-")
    if old.intersection(signature(c) for c in fresh):
        raise ValueError("Activity sets overlap between studies")
    return fresh


def presentations(sources: tuple[packing.Case, ...], name: str) -> list[planning.Trial]:
    """Preserve labels, costs and budgets. Only the ordered control sorts the activity list."""
    trials = []
    for source in sources:
        if name == "ordered":
            source = replace(source, activities=tuple(sorted(source.activities, key=lambda a: a.label)))
        for t in planning.trials(source):
            if t.variant in VARIANTS:
                trials.append(replace(t, task=replace(t.task, id=f"{name}/{t.task.id}")))
    return trials


def variants(sources: tuple[packing.Case, ...]) -> dict[str, list[planning.Trial]]:
    return {name: presentations(sources, name) for name in LIMITS}


def panels(by_variant: dict[str, list[planning.Trial]]) -> list[evaluation.Panel]:
    """Shuffle once so both completion limits see the same problem order."""
    return [
        replace(evaluation._panel("window", LIMITS[name], [t.task for t in trials]), name=name)
        for name, trials in by_variant.items()
    ]


def scores(trials: list[planning.Trial], rows: dict) -> tuple[report.Suite, Counter]:
    results = defaultdict(list)
    labels = Counter()
    for trial in trials:
        row = rows[trial.task.id]
        value = row["answer"].strip()
        disposition = planning.disposition(trial, value) if row["finish_reason"] == "stop" else "unfinished"
        labels[disposition] += 1
        exact = report._outcome(row, trial.case.case_id, trial.case.level, disposition == "correct", value == trial.foil)
        results[trial.variant].append(exact)
        results[trial.variant + "_set"].append(replace(exact, correct=disposition in {"correct", "format"}))
    for key, suffix in (("both", ""), ("both_sets", "_set")):
        results[key] = progress.all_pass({name: results[name + suffix] for name in VARIANTS})
    return dict(results), labels


def summarize(by_variant: dict[str, list[planning.Trial]], rows: dict) -> dict:
    outcomes = {}
    summary = {}
    for name, tasks in by_variant.items():
        groups, dispositions = scores(tasks, rows)
        outcomes[name] = groups
        summary[name] = {
            "scores": {k: progress.counts(items) for k, items in groups.items()},
            "errors": dict(dispositions),
            "joint_by_level": progress.describe_groups({k: groups[k] for k in ("both", "both_sets")}),
        }
    summary["paired"] = {
        name: {k: progress.paired(outcomes["original"][k], outcomes[name][k]) for k in ("both", "both_sets")}
        for name in ("ordered", "extended")
    }
    return summary


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=64)
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Measure both budgets on every problem and retain failures in all comparisons."""
    groups = variants(cases())
    rows = state_eval.collect_or_load(directory, panels(groups), evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / "window.json").write_text(
            json.dumps(summarize(groups, rows), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
