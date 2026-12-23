# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure reward diversity in four independent draws on development problems."""

import asyncio
import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import hard
from experiments.post_training.hierarchy163 import edit_study

DRAWS = 4


def panel() -> list[edit_study.Trial]:
    return [
        replace(t, temperature=1.0, draw=draw)
        for t in hard.panel("dev")
        if t.thinking and t.case.variant in ("direct", "conflict")
        for draw in range(DRAWS)
    ]


def score(path: Path) -> dict:
    trials = panel()
    rows = edit_study.load_rows(path, trials, edit_study.MODELS["snow"])
    if len(rows) != len(trials) or len({row["endpoint"] for row in rows.values()}) != 1:
        raise ValueError("Incomplete development run or multiple endpoints")
    report = {}
    for variant in ("direct", "conflict"):
        for domain in ("all", *sorted({t.case.domain for t in trials})):
            keys = [t.key for t in trials if t.case.variant == variant and domain in ("all", t.case.domain)]
            correct = Counter()
            group_sizes = Counter()
            for key in keys:
                group = key.rsplit("/", 1)[0]
                group_sizes[group] += 1
                correct[group] += int(rows[key]["scores"]["correct"])
            if set(group_sizes.values()) != {DRAWS}:
                raise ValueError("Missing draws")
            report[f"{variant}/{domain}"] = {
                "groups": len(group_sizes),
                "correct": sum(correct.values()),
                "mixed": sum(0 < n < DRAWS for n in correct.values()),
                "histogram": [sum(n == count for n in correct.values()) for count in range(DRAWS + 1)],
                "length": sum(rows[k]["finish"] == "length" for k in keys),
                "distractor": sum(rows[k]["scores"]["distractor"] for k in keys),
                "tokens": sum(rows[k]["usage"]["completion_tokens"] for k in keys),
            }
    return report


@click.command()
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--tag")
def main(path: Path, tag: str | None) -> None:
    """Sample with a deployment tag or rescore existing responses without a tag."""
    if tag is None:
        click.echo(json.dumps(score(path), indent=2))
        return
    if not re.fullmatch("[a-z0-9-]+", tag):
        raise click.BadParameter("Invalid deployment tag")
    asyncio.run(edit_study.run(panel(), f"ih163-edit-snow-{tag}", edit_study.MODELS["snow"], path, 72))


if __name__ == "__main__":
    main()
