# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare replicated first answers, keeping the original problem as the unit."""

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress, transfer_report
from experiments.post_training.hierarchy163.edit_report import _interval


def contrast(left: Sequence[Sequence[progress.Outcome]], right: Sequence[Sequence[progress.Outcome]]) -> dict:
    """Condition on the supplied policies and resample source cases within strata.

    We keep all repeat answers for a problem together. A run with better performance
    on one case and worse performance on another may have an unchanged mean.
    """
    if not left or len(left) != len(right):
        raise ValueError("Expected matched, nonempty repeat sets")
    n = len(left)
    runs = [progress.by_case(rows) for rows in (*left, *right)]
    if any(r.keys() != runs[0].keys() for r in runs[1:]):
        raise ValueError("Inconsistent question panels")
    deltas = []
    movements = Counter()
    recovered = Counter()
    for key in sorted(runs[0]):
        rows = [r[key] for r in runs]
        if len({r.stratum for r in rows}) != 1:
            raise ValueError(f"Inconsistent stratum for {key}")
        a = sum(row.correct for row in rows[:n])
        b = sum(row.correct for row in rows[n:])
        deltas.append((rows[0].stratum, b - a))
        movements[f"{a}/{b}"] += 1
        if a == 0 and b == n:
            unfinished = sum(row.finish != "stop" for row in rows[:n])
            recovered[unfinished] += 1
    return {
        "n": len(deltas),
        "repeats": n,
        "correct": [sum(row.correct for row in r.values()) for r in runs],
        "gain": sum(diff for _, diff in deltas) / (n * len(deltas)),
        "interval_95": [value / n for value in _interval(deltas)],
        "movements": dict(sorted(movements.items())),
        "stable_gains": movements[f"0/{n}"],
        "stable_losses": movements[f"{n}/0"],
        "stable_gains_by_prior_nonstops": dict(sorted(recovered.items())),
    }


def read_panels(specification: tuple[str, str, str], gsm: Path, ifeval: Path) -> dict[str, list[progress.Outcome]]:
    """Regenerate and validate the same tasks for every set of model replies."""
    endpoint, receipt, directory = specification
    panels, _ = transfer_report.scored(
        Path(directory), endpoint, None if receipt == "release" else Path(receipt), gsm, ifeval
    )
    groups = {}
    for name, variants in panels.items():
        for variant, rows in variants.items():
            groups[f"{name}/{variant}"] = rows
        if name != "ifeval":
            groups[f"{name}/joint"] = progress.all_pass(variants)
    return groups


@click.command()
@click.option("--left", type=(str, str, str), multiple=True, required=True, metavar="ENDPOINT RECEIPT DIRECTORY")
@click.option("--right", type=(str, str, str), multiple=True, required=True, metavar="ENDPOINT RECEIPT DIRECTORY")
@click.option("--gsm", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option("--ifeval", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
def main(
    left: tuple[tuple[str, str, str], ...], right: tuple[tuple[str, str, str], ...], gsm: Path, ifeval: Path
) -> None:
    """Repeat each argument once per pass. Use release as the untrained receipt."""
    runs = (*left, *right)
    if len({Path(d).resolve() for _, _, d in runs}) != len(runs):
        raise click.UsageError("Each inference pass requires a distinct result directory")
    samples = [read_panels(spec, gsm, ifeval) for spec in runs]
    if any(s.keys() != samples[0].keys() for s in samples):
        raise ValueError("Different comparison panels")
    result = {}
    for name in samples[0]:
        rows = [s[name] for s in samples]
        result[name] = contrast(rows[: len(left)], rows[len(left) :])
    click.echo(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
