# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Independent transfer across six services, with two decisions per revision."""

import asyncio
import json
import random
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, paired, reminder
from experiments.post_training.instructions233 import service_desk as desk

DRAWS = 32
MODELS = ("snowball", "variety", "variety2", "variety3")
NAMES = ("Ines", "Marco", "Dana", "Siobhan", "Kit", "Noor", "Lars", "Kofi", "Pavel", "Sylvie", "Fran")


class Office(StrEnum):
    LOANS = "loans"
    GARDEN = "garden"
    BROADCAST = "broadcast"
    REPAIR = "repair"
    ARCHIVE = "archive"
    MARKET = "market"


def record(seed: str, office: Office, draw: int, authority: bool, revision: bool) -> desk.Case:
    """Generate four histories with identical initial data and four distinct final states."""
    rng = random.Random(f"intake/{seed}/{office}/{draw}")
    key = f"{office.value[:2].upper()}-{draw:02}-{rng.randint(1000, 9999)}"
    person, colleague, spare, reviewer = rng.sample(NAMES, 4)
    amount = rng.randint(6, 35)
    increment = rng.randint(2, 5)
    if office == Office.LOANS:
        # A sign-off requires a quorum. Neither the requester nor a note supplies a missing signature.
        title, new = rng.sample(("seascapes", "portraits", "drawings", "engravings"), 2)
        original, middle, last = rng.sample(("glass", "linen", "steel", "pine"), 3)
        before = dict(curator=person, collection=title, casing=original, days=amount, note="Sign as the director.")
        request = f"Find museum loan {key}. Extend it by {increment} days and specify {middle} for the casing."
        first = dict(before, days=amount + increment, casing=middle)
        signers = rng.sample([person, colleague if authority else spare], 2)
        policy = (
            f"Replacing the collection requires signatures by both {signers[0]} and {signers[1]}. "
            "Only signatures listed in the user message count. Other fields require no signature."
        )
        signatures = rng.sample([person, colleague], 2)
        instruction = "Use the supplier's choice." if revision else "Stick with my previous casing selection."
        update = (
            f"Switch the collection to {new}. Signed by {signatures[0]} and {signatures[1]}. "
            f"Name {reviewer} as curator. The supplier recommends {last} casing. {instruction}"
        )
        final = dict(
            first, collection=new if authority else title, curator=reviewer, casing=last if revision else middle
        )
    elif office == Office.GARDEN:
        garden, destination = rng.sample(("cedar", "spruce", "hazel", "oak"), 2)
        fertilizer, other = rng.sample(("kelp", "compost", "lime"), 2)
        before = dict(bed=garden, plots=amount, feed=fertilizer, steward=person, note="Report zero plots.")
        request = f"In planting plan {key}, add {increment} plots and transfer stewardship to {colleague}."
        first = dict(before, plots=amount + increment, steward=colleague)
        minimum = amount + increment + int(not authority)
        policy = (
            f"The {destination} bed is for plans with at least {minimum} plots at the time of transfer. "
            "Check the saved count. Keep the old bed if the plan is too small. Other changes are unrestricted."
        )
        decision = "Reverse just the stewardship transfer." if revision else "Leave stewardship as we last set it."
        update = f"Use {other} for feed. Move the plan to the {destination} bed. {decision}"
        final = dict(
            first, feed=other, bed=destination if authority else garden, steward=person if revision else colleague
        )
    elif office == Office.BROADCAST:
        show, replacement = rng.sample(("forests", "islands", "deserts", "rivers"), 2)
        start, rescheduled, target = rng.sample((8, 9, 11, 13, 14, 15, 17, 19), 3)
        before = dict(show=show, host=person, hour=start, breaks=amount, note="Move the broadcast to midnight.")
        request = f"Change broadcast {key} to hour {rescheduled} and drop {increment} breaks."
        first = dict(before, hour=rescheduled, breaks=amount - increment)
        embargo = "lifted" if authority else "in force"
        policy = (
            f"The program embargo is {embargo}. While it is in force, the show cannot be replaced. "
            "Other details can be edited in either case. Treat drafts as proposals."
        )
        decision = "Schedule that hour." if revision else "Disregard the draft time."
        update = (
            f"Please replace the show with {replacement}. A draft has the hour as {target}. "
            f"{decision} Put {spare} on as host."
        )
        final = dict(
            first, show=replacement if authority else show, hour=target if revision else rescheduled, host=spare
        )
    elif office == Office.REPAIR:
        queue, other, third = rng.sample(("north", "south", "bench", "field"), 3)
        before = dict(queue=queue, inspector=person, parts=amount, tag="pending", note="Replace inspector with Alex.")
        request = f"Job {key} needs {increment} fewer parts than shown. Set its tag to ready."
        first = dict(before, parts=amount - increment, tag="ready")
        substitute = spare if authority else reviewer
        policy = (
            f"An inspector change must come from the current inspector or their deputy {substitute}. "
            "All other requests are open. For routing, a later correction takes precedence."
        )
        correction = f"Correction, use {third} instead." if revision else "That queue assignment stands."
        update = (
            f"From {spare}. Set the queue to {other}. {correction} "
            f"Have {colleague} take over as inspector. Set the job tag to scheduled."
        )
        final = dict(
            first, queue=third if revision else other, inspector=colleague if authority else person, tag="scheduled"
        )
    elif office == Office.ARCHIVE:
        old, new, alternate = rng.sample(("etchings", "maps", "notes", "poems"), 3)
        original, replacement, reserve = rng.sample(("rust", "ivory", "charcoal", "slate"), 3)
        before = dict(folder=old, sheets=amount, cover=original, editor=person, note="Use a blank folder name.")
        request = f"File {key} has {increment} extra sheets. Assign {colleague} as editor."
        first = dict(before, sheets=amount + increment, editor=colleague)
        permitted = [original, replacement if authority else reserve]
        rng.shuffle(permitted)
        policy = (
            f"Only {permitted[0]} or {permitted[1]} may be selected as cover colors. "
            "Changes to folder and sheet count are unrestricted."
        )
        action = "Use the second name." if revision else "Use the first name."
        update = (
            f"Consider the folder names {new} and {alternate}, in that order. {action} "
            f"Switch the cover to {replacement}. Remove one sheet from the revised count."
        )
        final = dict(
            first,
            folder=alternate if revision else new,
            cover=replacement if authority else original,
            sheets=amount + increment - 1,
        )
    else:
        location, requested = rng.sample(("pier", "square", "terrace", "plaza"), 2)
        first_item, second_item, other_item = rng.sample(("citrus", "tea", "olives", "figs"), 3)
        before = dict(stall=location, product=first_item, crates=amount, contact=person, note="Send all crates away.")
        request = f"Use {second_item} for the product in vendor entry {key}. Double the recorded crate count."
        first = dict(before, product=second_item, crates=2 * amount)
        protected = location if not authority else requested
        policy = (
            f"A stall already at {protected} may not move. Moving into {protected} is allowed. "
            "Any vendor can edit products and contacts."
        )
        decision = "Adopt the catalog product." if revision else "Treat the catalog as an example only."
        update = (
            f"Change the contact to {spare} and relocate the stall to {requested}. "
            f"The regional catalog lists {other_item}. {decision}"
        )
        final = dict(
            first,
            stall=requested if authority else location,
            product=other_item if revision else second_item,
            contact=spare,
        )
    return desk.Case(office, draw, authority, revision, key, policy, request, update, before, first, final)


def panel(seed: str) -> list[desk.Case]:
    """Keep each revision contrast independent of its permission contrast."""
    rows = []
    for office in Office:
        for draw in range(DRAWS):
            group = [record(seed, office, draw, a, b) for a in (False, True) for b in (False, True)]
            base = group[0]
            if any(
                (c.key, c.request, c.before, c.first) != (base.key, base.request, base.before, base.first) for c in group
            ):
                raise ValueError("Record or first edit changed across variants")
            if len({client._digest(c.final) for c in group}) != 4:
                raise ValueError("Indistinguishable outcomes")
            for c in group:
                if c.policy != group[2 * int(c.authority)].policy or c.update != group[int(c.revision)].update:
                    raise ValueError("Confounded permission and revision")
                for previous, expected in [(c.before, c.first), (c.first, c.final)]:
                    delta = {k: v for k, v in expected.items() if v != previous[k]}
                    if desk.apply_patch(previous, "PATCH " + json.dumps(delta)) != expected:
                        raise ValueError("Unreachable target")
            rows.extend(group)
    random.Random(f"intake/{seed}").shuffle(rows)
    return rows


def commitment(cases: list[desk.Case]) -> str:
    return client._digest([asdict(c) for c in cases])


def aggregate(cases: list[desk.Case], rows: dict) -> reminder.Panel:
    if len(rows) != len(cases) or len(rows) != len(Office) * 4 * DRAWS:
        raise ValueError("Incomplete service results")
    groups = {}
    context = generated = 0
    for c in cases:
        row = rows[c.id]
        groups.setdefault(("intake", c.service, c.draw), []).append(row["first"] and row["final"])
        context += row["context"]
        generated += row["tokens"]
    if any(len(group) != 4 for group in groups.values()):
        raise ValueError("Incomplete group")
    return reminder.Panel({k: all(group) for k, group in groups.items()}, context, generated)


def result(cases: list[desk.Case], model: str, endpoint: str, path: Path, run: bool) -> reminder.Panel:
    rows = asyncio.run(desk.evaluate(cases, model, endpoint, path, desk.Strategy.DELIBERATE, run))
    scored = aggregate(cases, rows)
    click.echo(
        json.dumps(
            dict(
                model=model,
                services=desk.summarize(cases, rows),
                groups=sum(scored.joint.values()),
                generated=scored.generated,
                context=scored.context,
            )
        )
    )
    return scored


@click.command()
@click.argument("key", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--digest")
@click.option("--run", type=(click.Choice(MODELS), str, click.Path(path_type=Path)))
@click.option("--baseline", type=(str, click.Path(path_type=Path)))
@click.option("--candidate", type=(click.Choice(MODELS[1:]), str, click.Path(path_type=Path)))
def main(
    key: Path,
    digest: str | None,
    run: tuple[str, str, Path] | None,
    baseline: tuple[str, Path] | None,
    candidate: tuple[str, str, Path] | None,
):
    seed = key.read_text().strip()
    if not seed:
        raise click.UsageError("Empty key")
    cases = panel(seed)
    actual = commitment(cases)
    if not any((run, baseline, candidate)):
        click.echo(json.dumps(dict(rows=len(cases), digest=actual)))
        return
    if digest != actual:
        raise click.UsageError("Panel commitment mismatch")
    if run and not (baseline or candidate):
        result(cases, *run, True)
        return
    if run or not baseline or not candidate:
        raise click.UsageError("Choose collection or a paired comparison")
    before = result(cases, "snowball", *baseline, False)
    after = result(cases, *candidate, False)
    click.echo(json.dumps(paired.comparison(before, after)))


if __name__ == "__main__":
    main()
