# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check short and long notices from the same event brief, with a changed venue."""

import json
import random
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from statistics import median

import click

from experiments.post_training.capabilities172 import (
    mechanisms,
    progress,
    state_eval,
    transfer_client,
    transfer_eval,
    transfer_report,
)

TOPICS = (
    "a neighborhood book exchange",
    "a beginner sketching workshop",
    "a community garden tour",
    "a photo walk",
    "a board game social",
    "an amateur astronomy meetup",
    "a group music rehearsal",
    "a local history exhibition",
)
ROOMS = ("Cedar", "Oriole", "Quarry", "Maple", "Rose", "Fern")
DAYS = ("Saturday", "Wednesday", "Monday", "Friday", "Tuesday", "Sunday")
MINIMUM = 300
CEILING = 120


class Request(StrEnum):
    FREE = "free"
    BRIEF = "brief"
    LONG = "long"
    PLAN = "plan"


REQUESTS = {
    Request.FREE: "",
    Request.BRIEF: f" Use fewer than {CEILING} words.",
    Request.LONG: f" Use at least {MINIMUM} words.",
    Request.PLAN: (
        f" Use at least {MINIMUM} words. Aim for four paragraphs of about 100 words each to leave some margin."
    ),
}


@dataclass(frozen=True)
class Event:
    key: str
    topic: str
    room: str
    replaced: str
    day: str
    code: str

    def task(self, request: Request) -> transfer_client.Task:
        prompt = (
            f"Write a public notice for first-time visitors to {self.topic}. "
            f"It is on {self.day}. The room changed from {self.replaced} to {self.room}. "
            f"The check-in code is {self.code}. Welcome visitors, explain what they might enjoy, "
            "suggest ways to prepare and say how to check in. "
            "Include the day, the new room name and the code exactly as written. "
            "Leave the previous room name out entirely. Return only the notice."
            + REQUESTS[request]
            + (" Count words by splitting on whitespace." if request != Request.FREE else "")
        )
        return transfer_client.Task(f"{self.key}/{request}", ({"role": "user", "content": prompt},))


def events() -> list[Event]:
    """Balance the rooms within each topic and alternate the omitted name."""
    result = []
    for i, topic in enumerate(TOPICS):
        for j, room in enumerate(ROOMS):
            replaced = ROOMS[(j + 1 + i % (len(ROOMS) - 1)) % len(ROOMS)]
            day = DAYS[(j + i) % len(DAYS)]
            result.append(Event(f"notice-{i}-{j}", topic, room, replaced, day, f"K{31+i*len(ROOMS)+j}"))
    return result


def panel() -> transfer_eval.Panel:
    tasks = [e.task(r) for e in events() for r in Request]
    random.Random(1722412).shuffle(tasks)
    return transfer_eval.Panel("notices", mechanisms.EXTENDED, tuple(tasks))


def grade(event: Event, request: Request, row: dict) -> dict[str, progress.Outcome]:
    """Measure literal hits and length independently, including caps in the denominator."""
    answer = row["answer"]
    words = len(answer.split())
    labels = set(re.findall(r"\w+", answer))
    old = event.replaced.casefold() in {v.casefold() for v in labels}
    facts = {event.room, event.code, event.day} <= labels and not old
    size = words > 0
    if request == Request.BRIEF:
        size = 0 < words < CEILING
    elif request in (Request.LONG, Request.PLAN):
        size = words >= MINIMUM
    return {
        k: transfer_report._outcome(row, event.key, event.topic, v, old)
        for k, v in {"labels": facts, "size": size, "both": facts and size}.items()
    }


def scores(rows: dict) -> dict[str, list[progress.Outcome]]:
    series = {}
    for r in Request:
        grouped = [grade(e, r, rows[e.task(r).id]) for e in events()]
        for metric in grouped[0]:
            series[f"{r}_{metric}"] = [g[metric] for g in grouped]
    for r in (Request.LONG, Request.PLAN):
        series[f"brief_and_{r}"] = progress.all_pass({k: series[f"{k}_both"] for k in (Request.BRIEF, r)})
    return series


def summary(rows: dict) -> dict:
    groups = scores(rows)
    lengths: dict[Request, float | None] = {}
    for r in Request:
        selected = [rows[e.task(r).id] for e in events()]
        counts = [len(x["answer"].split()) for x in selected if x["finish_reason"] == "stop"]
        lengths[r] = median(counts) if counts else None
    return {
        "outcomes": {k: progress.counts(v) for k, v in groups.items()},
        "median_stopped_words": lengths,
        "plan_effect": progress.paired(groups["long_both"], groups["plan_both"]),
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=32)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str, workers: int) -> None:
    plan = panel()
    rows = state_eval.collect_or_load(directory, [plan], transfer_eval.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / f"{plan.name}.json").write_text(json.dumps(summary(rows), sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
