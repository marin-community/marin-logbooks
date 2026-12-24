# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Distinguish a word target, paragraph structure and an omission reminder on new events."""

import json
import random
from enum import StrEnum
from pathlib import Path
from statistics import median

import click

from experiments.post_training.capabilities172 import (
    mechanisms,
    notice_length,
    progress,
    state_eval,
    transfer_client,
    transfer_eval,
)

TOPICS = (
    "a printmaking demonstration",
    "a community chess evening",
    "a beginners' dance class",
    "a seed exchange",
    "a neighborhood storytelling night",
    "a model railway showcase",
    "an introductory pottery session",
    "a local poetry reading",
)
ROOMS = ("Alder", "Cobalt", "Plover", "Jasper", "Juniper", "Lyra")
STRUCTURE = " Consider writing four paragraphs."
MARGIN = " Aim for 400 words in total to leave some margin."


class Cue(StrEnum):
    MINIMUM = "minimum"
    PARAGRAPHS = "paragraphs"
    TARGET = "target"
    BOTH = "both"
    GENERIC = "generic"
    OMISSION = "omission"


SUFFIXES = {
    Cue.MINIMUM: "",
    Cue.PARAGRAPHS: STRUCTURE,
    Cue.TARGET: MARGIN,
    Cue.BOTH: STRUCTURE + MARGIN,
    Cue.GENERIC: STRUCTURE + MARGIN + " Check the finished notice for any errors before replying.",
    Cue.OMISSION: STRUCTURE + MARGIN + " Check the finished notice for the old room name and remove it.",
}


def events() -> list[notice_length.Event]:
    result = []
    for i, topic in enumerate(TOPICS):
        for j, room in enumerate(ROOMS):
            old = ROOMS[(j + 1 + (3 * i + 1) % (len(ROOMS) - 1)) % len(ROOMS)]
            day = notice_length.DAYS[(i - j + 1) % len(notice_length.DAYS)]
            result.append(notice_length.Event(f"writing-{i}-{j}", topic, room, old, day, f"Y{23+i*len(ROOMS)+j}"))
    return result


def task(event: notice_length.Event, cue: Cue) -> transfer_client.Task:
    (first,) = event.task(notice_length.Request.LONG).messages
    return transfer_client.Task(f"{event.key}/{cue}", (dict(first, content=first["content"] + SUFFIXES[cue]),))


def panel() -> transfer_eval.Panel:
    prompts = [task(e, c) for e in events() for c in Cue]
    random.Random(172433).shuffle(prompts)
    return transfer_eval.Panel("planning_notices", mechanisms.EXTENDED, tuple(prompts))


def summarize(rows: dict) -> dict:
    """Apply the identical minimum and label checks to all six requests on every event."""
    series = {}
    checks = {}
    lengths: dict[Cue, float | None] = {}
    for cue in Cue:
        graded = []
        sizes = []
        for event in events():
            row = rows[task(event, cue).id]
            graded.append(notice_length.grade(event, notice_length.Request.LONG, row))
            if row["finish_reason"] == "stop":
                sizes.append(len(row["answer"].split()))
        lengths[cue] = median(sizes) if sizes else None
        series[cue] = [g["both"] for g in graded]
        checks[cue] = {k: progress.counts([g[k] for g in graded]) for k in graded[0]}
    comparisons = {}
    for left, right in (
        (Cue.MINIMUM, Cue.TARGET),
        (Cue.MINIMUM, Cue.PARAGRAPHS),
        (Cue.PARAGRAPHS, Cue.BOTH),
        (Cue.TARGET, Cue.BOTH),
        (Cue.GENERIC, Cue.OMISSION),
        (Cue.BOTH, Cue.OMISSION),
    ):
        comparisons[f"{left}_to_{right}"] = progress.paired(series[left], series[right])
    return {"checks": checks, "median_stopped_words": lengths, "comparisons": comparisons}


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str, workers: int) -> None:
    plan = panel()
    rows = state_eval.collect_or_load(directory, [plan], transfer_eval.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / f"{plan.name}.json").write_text(json.dumps(summarize(rows), sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
