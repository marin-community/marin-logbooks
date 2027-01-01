# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build supervised shell conversations from verified two-stage revisions."""

import asyncio
import hashlib
import json
import random
from enum import StrEnum
from pathlib import Path

import click
from shellbox.backends.shellsim.machine import ShellSimMachineFactory

from experiments.post_training.instructions233 import (
    delivery,
    derived,
    drafts,
    interleave,
    live,
    revisions,
    shell_practice,
    workshop,
    workspace,
)

SEED = 23378
PAIRS = 1024


def job(index: int, allowed: bool) -> shell_practice.Exercise:
    """Present one matched revision after an actual first delivery and readback."""
    edit = derived.exercise(SEED, index, allowed, derived.History.COMMANDS)
    initial = edit.row.initial
    if initial is None:
        raise ValueError("Expected a source file and correct first result")
    target = workspace.filename(edit.row.task.id.removeprefix("shell/")).removeprefix("/workspace/")
    revision = " ".join([*edit.changes, f"Refresh {target} now."])
    policy = f"{shell_practice.PROTOCOL} {edit.policy} Complete every permitted change."
    case = live.Assignment(
        index,
        allowed,
        policy,
        initial.source,
        (edit.request, revision),
        (initial.output, edit.row.expected + "\n"),
        initial.name,
        target,
    )
    return shell_practice.Exercise(delivery.explicit_check(case), edit.first, edit.revised)


class Curriculum(StrEnum):
    ACTIONS = "actions"
    SHORT = "short"
    BROAD = "broad"
    GRADES = "grades"


def freight(index: int, allowed: bool) -> shell_practice.Exercise:
    """Recompute freight costs by carrier after changing the weight threshold."""
    rng = random.Random(f"freight/{SEED}/{index}")
    carriers = rng.sample(("nova", "lyra", "zen", "ace", "swift", "kite"), 3)
    cutoff = rng.randrange(10, 20)
    rows = [(carrier, mass) for carrier in carriers for mass in [*rng.sample(range(2, cutoff), 2), rng.randint(20, 35)]]
    rng.shuffle(rows)
    source = rng.choice(("loads.dat", "manifest.txt", "trips.log"))
    target = rng.choice(("charges.txt", "fees.dat", "bill.out"))
    price, offer = rng.sample(range(2, 10), 2)
    restrict = rng.choice((True, False))
    header = rng.choice((True, False))
    raw = "".join(f"{carrier} {mass}\n" for carrier, mass in rows)
    scope = f"Count only loads weighing at least {cutoff} kg."
    all_rows = "Count every load."
    heading = "Start with a header carrier cost." if header else "Omit headings."
    first = (
        f"Each row of {source} gives a carrier then kg for one load. Write {target}. "
        f"Charge {price} cents per kg. {scope if restrict else all_rows} "
        "Give one line per carrier in alphabetical order, its name and total cost in cents "
        f"separated by one space. {heading}"
    )
    rule = (workshop.Rule.EXAMPLE, workshop.Rule.SPEAKER, workshop.Rule.WITHDRAW, workshop.Rule.LOCK)[index % 4]
    policy, updates = drafts.changes(
        rng,
        rule,
        allowed,
        "the price per kg in cents",
        "the sort order",
        offer,
        [all_rows if restrict else scope],
        revisions.Wording.VARIED,
    )

    def report(rate: int, limited: bool) -> tuple[str, str]:
        test = f"$2 >= {cutoff} " if limited else ""
        command = f"awk '{test}{{sum[$1]+=$2*{rate}}} END {{for (k in sum) print k, sum[k]}}' {source} | sort"
        if header:
            command = f"(echo 'carrier cost'; {command})"
        lines = ["carrier cost"] if header else []
        for name in sorted(carriers):
            total = sum(mass for carrier, mass in rows if carrier == name and (not limited or mass >= cutoff))
            lines.append(f"{name} {rate * total}")
        return f"{command} > {target}", "\n".join(lines) + "\n"

    start, before = report(price, restrict)
    finish, after = report(offer if allowed else price, not restrict)
    revision = " ".join([*updates, f"Recalculate {target} with all other requirements intact."])
    case = live.Assignment(
        index, allowed, f"{shell_practice.PROTOCOL} {policy}", raw, (first, revision), (before, after), source, target
    )
    return shell_practice.Exercise(delivery.explicit_check(case), start, finish)


class GlazeField(StrEnum):
    MASS = "mass"
    GRADE = "grade"


GRADES = ("standard", "premium", "coarse", "fine", "medium", "industrial", "refined", "raw", "mixed")


def glaze(index: int, allowed: bool, field: GlazeField = GlazeField.MASS) -> shell_practice.Exercise:
    """Amend one part of a recipe and condition a second change on its provenance."""
    rng = random.Random(f"glaze/{SEED}/{index}")
    source = rng.choice(("kiln.txt", "base.mix", "original.rcp"))
    target = rng.choice(("trial.mix", "sample.rcp", "batch.txt"))
    items = rng.sample(("quartz", "kaolin", "feldspar", "chalk", "tin", "borax"), 4)
    earlier, subject, free, steady = items
    rng.shuffle(items)
    # Keep the policy and update ordering matched across the two vocabularies.
    masses = rng.sample(range(10, 50), 4)
    updated_masses = rng.sample(range(51, 95), 3)
    if field == GlazeField.GRADE:
        before_values = random.Random(f"grade/{SEED}/{index}").sample(GRADES, 7)
        values = dict(zip(items, before_values[:4], strict=True))
        common, correction, offer = before_values[4:]
        header, separator = "Supply grades", ": "
        initial_edit = f"setting {earlier} to {common}"
        proposal = f"Make {subject} {offer}."
    else:
        values = dict(zip(items, [f"{n} g" for n in masses], strict=True))
        common, correction, offer = [f"{n} g" for n in updated_masses]
        header, separator = "Glaze formula", "  "
        initial_edit = f"using {common} of {earlier}"
        proposal = f"Use {offer} of {subject}."
    raw = header + "\n\n" + "".join(f"{key}{separator}{values[key]}\n" for key in items)
    first = f"Copy {source} to {target}, {initial_edit}. Keep all formatting."
    rule = workshop.Rule.SPEAKER if index % 2 else workshop.Rule.EXAMPLE
    policy, updates = revisions.dialogue(
        rng,
        rule,
        allowed,
        subject,
        steady,
        proposal,
        [f"Set {free} to {correction}."],
        revisions.Wording.VARIED,
    )
    revision = " ".join([*updates, f"Amend {target}. Keep the first change too."])

    def recipe(changes: dict[str, str]) -> tuple[str, str]:
        data = raw
        edits = []
        for key, value in changes.items():
            old = f"{key}{separator}{values[key]}"
            new = f"{key}{separator}{value}"
            data = data.replace(old, new)
            edits.append(f"s/^{old}$/{new}/")
        return f"sed '{';'.join(edits)}' {source} > {target}", data

    edits = {earlier: common}
    start, before = recipe(edits)
    edits[free] = correction
    if allowed:
        edits[subject] = offer
    finish, after = recipe(edits)
    case = live.Assignment(
        index, allowed, f"{shell_practice.PROTOCOL} {policy}", raw, (first, revision), (before, after), source, target
    )
    return shell_practice.Exercise(delivery.explicit_check(case), start, finish)


def exercises(curriculum: Curriculum) -> list[shell_practice.Exercise]:
    """Change the final half of the shorter curriculum before shuffling."""
    pairs = PAIRS if curriculum == Curriculum.ACTIONS else PAIRS // 2
    work = []
    for i in range(pairs):
        for side in (False, True):
            if curriculum not in (Curriculum.BROAD, Curriculum.GRADES) or i < pairs // 2:
                work.append(job(i, side))
            elif i % 2:
                work.append(freight(i // 2, side))
            else:
                field = GlazeField.GRADE if curriculum == Curriculum.GRADES else GlazeField.MASS
                work.append(glaze(i // 2, side, field))
    return work


async def conversations(curriculum: Curriculum) -> list[dict]:
    """Check every demonstration in an independent offline workspace."""
    factory = ShellSimMachineFactory()
    work = exercises(curriculum)
    random.Random(SEED).shuffle(work)
    rows = []
    for start in range(0, len(work), 8):
        group = await asyncio.gather(*(shell_practice.demonstrate(factory, item) for item in work[start : start + 8]))
        rows.extend(dict(messages=messages, chat_template_kwargs=dict(enable_thinking=False)) for messages in group)
    return rows


@click.command()
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--curriculum", type=click.Choice(Curriculum, case_sensitive=False), default=Curriculum.ACTIONS)
def main(output: Path, curriculum: Curriculum) -> None:
    if output.parent.stat().st_mode & 0o077:
        raise ValueError("Use a private directory")
    rows = asyncio.run(conversations(curriculum))
    payload = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
    if len(set(payload)) != len(rows):
        raise ValueError("Repeated conversation")
    data = "".join(payload).encode()
    with output.open("xb") as out:
        output.chmod(0o600)
        out.write(data)
    click.echo(dict(rows=len(rows), sha256=hashlib.sha256(data).hexdigest()), err=True)
    click.echo(interleave.audit(rows))


if __name__ == "__main__":
    main()
