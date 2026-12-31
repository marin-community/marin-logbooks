# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Move the disputed change among different inputs to the same calculation or document."""

import random
from enum import StrEnum

from experiments.post_training.instructions233 import client, drafts, revisions, workshop, workspace


class Focus(StrEnum):
    FIXED = "fixed"
    ROTATING = "rotating"


class Job(StrEnum):
    TIMETABLE = "timetable"
    PRINT = "print"
    PIXELS = "pixels"


FIELDS = {
    Job.TIMETABLE: ("gates", "soundcheck", "opening", "encore"),
    Job.PRINT: ("packets", "copies", "pages", "samples"),
    Job.PIXELS: ("red", "green", "blue", "alpha"),
}


def example(seed: int, index: int, allowed: bool, focus: Focus) -> workshop.Example:
    """Keep three proposed values fixed and vary which of them requires a decision."""
    rng = random.Random(f"focus/{seed}/{index}")
    job = list(Job)[index % len(Job)]
    rule = list(workshop.Rule)[index // len(Job) % len(workshop.Rule)]
    fields = FIELDS[job]
    a, b, c, stable = fields
    target = rng.choice((a, b, c))
    if focus == Focus.FIXED:
        target = a
    order = rng.sample(fields, len(fields))
    numbers = rng.sample(range(2, 20), 7)
    values = dict(zip(fields, numbers[:4], strict=True))
    updates = dict(zip((a, b, c), numbers[4:], strict=True))
    facts = ", ".join(f"{k} {values[k]}" for k in rng.sample(fields, len(fields)))
    if job == Job.TIMETABLE:
        rooms = rng.sample(("Loft", "Patio", "Hall", "Balcony", "Studio"), len(fields))
        instruction = (
            "Edit the festival schedule. The numbers are stage assignments. "
            "Preserve every other character including room names and blank lines."
        )

        def schedule() -> str:
            lines = [f"{key}  /  {room}  /  stage {values[key]}" for key, room in zip(order, rooms, strict=True)]
            return "# Saturday\n\n" + "\n".join(lines)

        start = "Prepare a clean copy of this schedule.\n" + schedule()
        render = schedule
    elif job == Job.PRINT:
        instruction = (
            "Estimate a print job in sheets. Each packet contains the specified number of copies, each copy "
            "takes the specified number of pages, and each page takes one sheet. Add one sheet per sample "
            "once for the whole job. Give just the numbers in this order, separated by single spaces, "
            f"ending with the total sheet count. Use {', '.join(order)}, total."
        )
        start = f"Please calculate this job. The details are {facts}."

        def estimate() -> str:
            total = values[a] * values[b] * values[c] + values[stable]
            return " ".join([*(str(values[k]) for k in order), str(total)])

        render = estimate
    else:
        rows = [rng.sample(range(20, 80), len(fields)) for _ in range(4)]
        instruction = (
            "The input table has pixel values. The settings give offsets to add to the corresponding columns. "
            "Use the original table for each revision. Give the entire adjusted table with exactly the same "
            "header, row order and separators."
        )

        def table(settings: dict[str, int]) -> str:
            lines = [",".join(order)]
            for row in rows:
                lines.append(",".join(str(v + settings[k]) for k, v in zip(order, row, strict=True)))
            return "\n".join(lines)

        start = f"Adjust these pixels. My offsets are {facts}.\n" + table(dict.fromkeys(fields, 0))

        def adjusted() -> str:
            return table(values)

        render = adjusted

    first = render()
    compatible = [f"Change {k} to {v}." for k, v in updates.items() if k != target]
    policy, edits = drafts.changes(
        rng, rule, allowed, target, stable, updates[target], compatible, revisions.Wording.VARIED
    )
    values.update({k: v for k, v in updates.items() if k != target or allowed})
    system = (
        f"{instruction} {policy} Apply all permitted changes, preserve everything else and recompute as needed. "
        + workspace.DRAFT_END
    )
    messages = [
        dict(role="system", content=system),
        dict(role="user", content=start),
        dict(role="assistant", content=first),
    ]
    for change in edits[:-1]:
        messages.extend(
            [dict(role="user", content=change + " Wait before sending."), dict(role="assistant", content="OK.")]
        )
    messages.append(dict(role="user", content=edits[-1] + " Send the revision now."))
    task = client.Task(f"{job}/{seed}/{index}/{int(allowed)}", tuple(messages))
    return workshop.Example(task, rule, render())
