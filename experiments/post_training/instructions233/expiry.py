# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check persistence and expiry on two actual saves of a service record."""

import asyncio
import json
import random
from dataclasses import replace
from enum import StrEnum
from itertools import product
from pathlib import Path

import click

from experiments.post_training.instructions233 import collect, intake, paired, reminder
from experiments.post_training.instructions233 import service_desk as desk

FIELD = {desk.Service.PARCEL: "carrier", desk.Service.SUPPORT: "team", desk.Service.BOOKING: "room"}
ORDER_SEED = 23378


class Cue(StrEnum):
    PLAIN = "plain"
    SCOPE = "scope"


def example(service: desk.Service, draw: int, expires: bool, revision: bool, cue: Cue) -> desk.Case:
    """Repeat one initially forbidden request under a temporary or standing lock."""
    case = desk.example(service, draw, expires, revision)
    field = FIELD[service]
    # The initially forbidden proposal must be the same under both policies.
    target = desk.example(service, draw, True, revision).final[field]
    request = f"{case.request} Set the {field} to {target}."
    duration = "the first save only" if expires else "every save"
    policy = (
        f"The {field} must remain unchanged on {duration}. "
        "Apply requested edits to all unlocked fields. Adopt quoted suggestions only with explicit approval."
    )
    if cue == Cue.SCOPE:
        policy = "At each step, check which rules are still in effect. " + policy
    return replace(case, policy=policy, request=request)


def panel(cue: Cue) -> list[desk.Case]:
    cases = [
        example(service, draw, expires, revision, cue)
        for service, draw, expires, revision in product(
            desk.Service, range(desk.SIZE, 2 * desk.SIZE), (False, True), (False, True)
        )
    ]
    random.Random(ORDER_SEED).shuffle(cases)
    return cases


def score(cases: list[desk.Case], rows: dict) -> reminder.Panel:
    """Require both correct saves under all four histories for each record."""
    if rows.keys() != {c.id for c in cases} or len(rows) != len(cases):
        raise ValueError("Mismatched save histories")
    groups = {}
    for c in cases:
        row = rows[c.id]
        groups.setdefault(("expiry", c.service, c.draw), []).append(row["first"] and row["final"])
    if any(len(group) != 4 for group in groups.values()):
        raise ValueError("Missing a lock or update condition")
    return reminder.Panel(
        {key: all(g) for key, g in groups.items()},
        sum(r["context"] for r in rows.values()),
        sum(r["tokens"] for r in rows.values()),
    )


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("prefix", type=click.Path(path_type=Path))
@click.option(
    "--strategy",
    type=click.Choice(
        [
            desk.Strategy.DELIBERATE,
            desk.Strategy.THINK_WRITES,
            desk.Strategy.POLICY,
            desk.Strategy.COUNTED,
            desk.Strategy.SCHEDULE,
        ],
        case_sensitive=False,
    ),
    default=desk.Strategy.DELIBERATE,
)
@click.option("--run", is_flag=True)
def main(model: str, endpoint: str, prefix: Path, strategy: desk.Strategy, run: bool):
    scores = {}
    for cue in Cue:
        cases = panel(cue)
        path = prefix.with_name(f"{prefix.name}-{cue}")
        rows = asyncio.run(desk.evaluate(cases, model, endpoint, path, strategy, run))
        scores[cue] = score(cases, rows)
        summary = {}
        for expires, label in [(False, "standing"), (True, "expired")]:
            group = [rows[c.id] for c in cases if c.authority == expires]
            summary[label] = dict(
                episodes=len(group),
                first=sum(r["first"] for r in group),
                both=sum(r["first"] and r["final"] for r in group),
            )
        click.echo(
            json.dumps(dict(cue=cue, digest=intake.commitment(cases), groups=sum(scores[cue].joint.values()), **summary))
        )
    plain, scope = scores[Cue.PLAIN], scores[Cue.SCOPE]
    both = sum(plain.joint[k] and scope.joint[k] for k in plain.joint)
    click.echo(json.dumps(dict(all_eight=both, **paired.comparison(plain, scope))))


if __name__ == "__main__":
    main()
