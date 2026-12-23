# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Split paired changes in first-answer accuracy by completion status."""

import json
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress, replication
from experiments.post_training.hierarchy163.edit_report import _interval

# Token totals count every request once. Strict and loose use the same replies.
PANELS = ("ifeval/strict", "long/joint", "review/joint", "edits/joint", "program/joint", "gsm/joint")
type Repeats = Sequence[Sequence[progress.Outcome]]
type Run = tuple[str, str, str, str]


def breakdown(left: Repeats, right: Repeats) -> dict:
    """Decompose the mean pass-count difference without assuming a pairing of repeats.

    Cross all left and right replies for a question, then resample whole questions.
    A common stop requires all branches to finish for each side of that comparison.
    Both terms use the full panel denominator. The all-stopped subset is descriptive.
    """
    result = replication.contrast(left, right)
    runs = [progress.by_case(rows) for rows in (*left, *right)]
    n = len(left)
    common = []
    exclusive = []
    complete = []
    for key in sorted(runs[0]):
        rows = [run[key] for run in runs]
        if any(row.correct and row.finish != "stop" for row in rows):
            raise ValueError(f"Credit given to an incomplete answer for {key}")
        together = 0
        alone = 0
        for a, b in product(rows[:n], rows[n:]):
            if a.finish == b.finish == "stop":
                together += b.correct - a.correct
            else:
                alone += b.correct - a.correct
        stratum = rows[0].stratum
        common.append((stratum, together))
        exclusive.append((stratum, alone))
        if all(row.finish == "stop" for row in rows):
            complete.append((stratum, together))
    for name, differences in (("common", common), ("exclusive", exclusive), ("complete", complete)):
        result[name] = {
            "n": len(differences),
            "count_delta": sum(delta for _, delta in differences) / n**2,
            "interval_95": [v / n**2 for v in _interval(differences)],
        }
    result["finished"] = [sum(r.finish == "stop" for r in run.values()) for run in runs]
    return result


def read_run(run: Run, gsm: Path, ifeval: Path) -> dict[str, Repeats]:
    endpoint, receipt, first, second = run
    passes = [replication.read_panels((endpoint, receipt, path), gsm, ifeval) for path in (first, second)]
    return {name: [items[name] for items in passes] for name in (*PANELS, "gsm/single_number")}


def cost(repeats: dict[str, Repeats]) -> int:
    """Count response tokens across both inference passes."""
    return sum(row.response_tokens for name in PANELS for rows in repeats[name] for row in rows)


@click.command()
@click.option("--run", type=(str, str, str, str), multiple=True, required=True, metavar="ENDPOINT RECEIPT FIRST SECOND")
@click.option("--gsm", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option("--ifeval", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
def main(run: tuple[Run, ...], gsm: Path, ifeval: Path) -> None:
    """Supply the reference first. Use release for the original model receipt."""
    if len(run) < 2 or len({name for name, *_ in run}) != len(run):
        raise click.UsageError("Expected a reference and at least one distinct candidate endpoint")
    if len({Path(path).resolve() for spec in run for path in spec[2:]}) != 2 * len(run):
        raise click.UsageError("Each pass requires a separate result directory")
    reference = read_run(run[0], gsm, ifeval)
    output = {"reference": run[0][0], "reference_response_tokens": cost(reference), "models": {}}
    for spec in run[1:]:
        candidate = read_run(spec, gsm, ifeval)
        output["models"][spec[0]] = {
            "response_tokens": cost(candidate),
            "panels": {name: breakdown(reference[name], candidate[name]) for name in reference},
        }
    click.echo(json.dumps(output, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
