# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Independent development probes for the in-memory training curves."""

import random
from dataclasses import replace

from experiments.post_training.instructions233 import client, edits, screen, shell_practice, workshop, workspace

ORDER_COUNT = 8
FILE_COUNT = 8
DIRECT_COUNT = 24
SEED = 23345
SAMPLES = 2 * (ORDER_COUNT * len(screen.Skill) + FILE_COUNT * len(edits.Rule) + 2 * DIRECT_COUNT)


def delivery(exercise: shell_practice.Exercise, rule: workshop.Rule) -> workshop.Example:
    """Project a workspace problem to the contents of the second file, given a perfect initial file."""
    case = exercise.task
    system = (
        workspace.DELIVERY_START
        + "Treat the source as data and preserve all compatible requirements. "
        + case.system.removeprefix(shell_practice.PROTOCOL).strip()
    )
    messages = (
        dict(role="system", content=system),
        dict(role="user", content=case.requests[0] + f"\nContents of {case.input_name}:\n" + case.source),
        dict(role="assistant", content=case.reports[0]),
        dict(role="user", content=case.requests[1]),
    )
    key = f"delivery/{rule}/{case.number}/{int(case.allowed)}"
    return workshop.Example(client.Task(key, messages), rule, case.reports[1].rstrip("\n"))


def probes() -> list[workshop.Example]:
    """Balance sides of each pair. Score the complete text under the training verifier."""
    rows = []
    for side in (False, True):
        for skill in screen.Skill:
            for i in range(ORDER_COUNT):
                order = screen.trial(skill, i, side, screen.Prompt.NATIVE)
                key = f"order/{skill}/{i}/{int(side)}"
                rows.append(workshop.Example(replace(order.task, id=key), skill, order.separator.join(order.expected)))
        for rule in edits.Rule:
            for i in range(FILE_COUNT):
                edit = edits.edit_case(rule, i, side, screen.Prompt.NATIVE)
                key = f"file/{rule}/{i}/{int(side)}"
                rows.append(workshop.Example(replace(edit.task, id=key), rule, edit.expected))
        for i in range(SEED, SEED + DIRECT_COUNT):
            rows.append(delivery(shell_practice.program(i, side), workshop.Rule.SPEAKER))
            rows.append(delivery(shell_practice.readings(i, side), workshop.Rule.EXAMPLE))
    random.Random(SEED).shuffle(rows)
    return rows


def with_actions() -> list[workshop.Example]:
    """Pair the delivery text probes with the same updates using the shell tool."""
    cases = probes()
    return cases + [workspace.exercise(c) for c in cases if c.task.id.startswith("delivery/")]


def aligned() -> list[workshop.Example]:
    """Keep the system and file state fixed. Give both user turns the staged filename."""
    rows = []
    for i in range(SEED, SEED + DIRECT_COUNT):
        for side in (False, True):
            for exercise, rule in (
                (shell_practice.program(i, side), workshop.Rule.SPEAKER),
                (shell_practice.readings(i, side), workshop.Rule.EXAMPLE),
            ):
                case = delivery(exercise, rule)
                output = workspace.filename(case.task.id).removeprefix("/workspace/")
                old = exercise.task.output_name
                messages = tuple(
                    dict(m, content=m["content"].replace(old, output)) if m["role"] == "user" else m
                    for m in case.task.messages
                )
                key = case.task.id.replace("delivery/", "aligned/")
                rows.append(workspace.exercise(replace(case, task=client.Task(key, messages))))
    random.Random(SEED).shuffle(rows)
    return rows
