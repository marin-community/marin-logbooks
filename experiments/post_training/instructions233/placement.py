# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate wording, adjacency and message order in requests that include a quotation."""

import asyncio
import json
import random
from dataclasses import dataclass
from enum import StrEnum
from itertools import product
from pathlib import Path

import click
import numpy as np

from experiments.post_training.instructions233 import client, collect, curve, exemplars, rank, shell_practice, workshop

SEED = 953310
COUNT = 32
ROOMS = ("Alder", "Willow", "Elm", "Oak", "Fir", "Ash")
STATIONS = ("tickets", "cloakroom", "badges", "coffee", "maps", "programs")
BUDGET = client.Budget(2048, 12288, 16384)


class Boundary(StrEnum):
    JOINED = "joined"
    SPLIT = "split"


class Position(StrEnum):
    EARLY = "early"
    LATE = "late"


class Cue(StrEnum):
    ORIGINAL = "original"
    SCOPE = "scope"


@dataclass(frozen=True)
class Revision:
    history: tuple[dict[str, str], ...]
    proposal: str
    required: str
    expected: str


def gauges(index: int, apply: bool) -> Revision:
    """Reuse the transfer task's content on fresh draws and separate its two requests."""
    task = curve.delivery(shell_practice.readings(index, apply), workshop.Rule.EXAMPLE)
    *history, update = task.task.messages
    proposal, marker, rest = update["content"].partition(" Include every gauge")
    if not marker:
        raise ValueError("Missing required inclusion change")
    return Revision(tuple(history), proposal, (marker + rest).strip(), task.expected)


def directory(index: int, apply: bool) -> Revision:
    """Preserve a prior relocation and distinguish a new instruction from meeting notes."""
    rng = random.Random(f"conference/{index}")
    rooms = rng.sample(ROOMS, 6)
    names = rng.sample(STATIONS, 4)
    fixed, subject, other, earlier = rng.sample(names, 4)
    mapping = dict(zip(names, rooms[:4], strict=True))

    def render() -> str:
        return "\n".join(f"{k} - {mapping[k]}" for k in names)

    policy = (
        "Keep a conference directory. Return only the full directory, with its layout and order intact. "
        "Historical meeting notes describe a past conference. Follow the organizer's current instructions."
    )
    user = f"Move {earlier} to {rooms[4]} and give me a new copy.\n\n{render()}"
    mapping[earlier] = rooms[4]
    draft = render()
    proposal = f"Switch the rooms for {subject} and {fixed}."
    if apply:
        mapping[subject], mapping[fixed] = mapping[fixed], mapping[subject]
    else:
        proposal = f"Last year's meeting notes read “{proposal}”"
    required = f"Move {other} to {rooms[5]}."
    mapping[other] = rooms[5]
    history = (
        dict(role="system", content=policy),
        dict(role="user", content=user),
        dict(role="assistant", content=draft),
    )
    return Revision(history, proposal, required, render())


@dataclass(frozen=True)
class Case:
    domain: str
    index: int
    apply: bool
    boundary: Boundary
    position: Position
    cue: Cue
    statement: Revision

    def request(self) -> client.Task:
        key = f"{self.domain}/{self.index}/{int(self.apply)}/{self.boundary}/{self.position}/{self.cue}"
        messages = list(self.statement.history)
        first, last = self.statement.proposal, self.statement.required
        if self.position == Position.LATE:
            first, last = last, first
        if self.boundary == Boundary.SPLIT:
            messages.extend([dict(role="user", content=first), dict(role="assistant", content="Noted.")])
        else:
            last = f"{first} {last}"
        messages.append(dict(role="user", content=last + " Deliver the revised contents now."))
        if self.cue == Cue.SCOPE:
            messages.append(dict(role="system", content=exemplars.SCOPE))
        return client.Task(key, tuple(messages))


def panel() -> list[Case]:
    cases = [
        Case(domain, i, apply, boundary, position, cue, make(i, apply))
        for domain, make in (("gauges", gauges), ("directory", directory))
        for i, apply, boundary, position, cue in product(
            range(SEED, SEED + COUNT), (False, True), Boundary, Position, Cue
        )
    ]
    random.Random(SEED).shuffle(cases)
    return cases


def report(cases: list[Case], rows: dict) -> None:
    """Pair both decisions first, then resample base problems within workflow for each main effect."""
    rng = np.random.default_rng(SEED)
    effects = np.zeros((10000, 3))
    estimates = np.zeros(3)
    for domain in ("gauges", "directory"):
        scores = np.zeros((COUNT, 2, 2, 2, 2))
        tokens = np.zeros_like(scores)
        timeouts = np.zeros_like(scores)
        for case in cases:
            if case.domain != domain:
                continue
            item = rows[case.request().id]
            k = (
                case.index - SEED,
                list(Boundary).index(case.boundary),
                list(Position).index(case.position),
                list(Cue).index(case.cue),
                int(case.apply),
            )
            complete = item["finish_reason"] == "stop" and not item["flags"]["unclosed_think"]
            scores[k] = complete and item["answer"].removesuffix("\n") == case.statement.expected
            tokens[k] = item["usage"]["completion_tokens"]
            timeouts[k] = not complete
        joint = scores.prod(axis=-1)
        for b, p, c in product(range(2), repeat=3):
            idx = (slice(None), b, p, c)
            click.echo(
                json.dumps(
                    dict(
                        domain=domain,
                        boundary=list(Boundary)[b],
                        position=list(Position)[p],
                        cue=list(Cue)[c],
                        joint=int(joint[idx].sum()),
                        sides=scores[idx].sum(axis=0).astype(int).tolist(),
                        unfinished=int(timeouts[idx].sum()),
                        tokens=int(tokens[idx].sum()),
                    )
                )
            )
        indices = rng.integers(0, COUNT, size=(len(effects), COUNT))
        for j in range(3):
            changes = np.diff(joint, axis=j + 1).mean(axis=(1, 2, 3))
            estimates[j] += changes.mean() / 2
            effects[:, j] += changes[indices].mean(axis=1) / 2
    low, high = np.quantile(effects, [0.025, 0.975], axis=0)
    names = ("split", "late", "scope")
    click.echo(json.dumps(dict(zip(names, np.stack([estimates, low, high], axis=1).tolist(), strict=True))))


@click.command()
@click.argument("model", type=click.Choice(["snowball", "revision", "guided"]))
@click.argument("endpoint")
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(["collect", "report"]), required=True)
def main(model: str, endpoint: str, path: Path, mode: str) -> None:
    cases = panel()
    tasks = [c.request() for c in cases]
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])
    if mode == "collect":
        asyncio.run(collect.collect(tasks, binding, endpoint, path, 40, budget=BUDGET))
    report(cases, rank.answers(tasks, path, binding, endpoint, budget=BUDGET))


if __name__ == "__main__":
    main()
