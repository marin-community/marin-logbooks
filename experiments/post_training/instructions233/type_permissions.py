# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure joint compliance when permission to change quantity and field types vary independently."""

import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, collect, contracts, paired, rank, reminder


def outcomes(orders: list[contracts.Order], rows: dict, cue: contracts.Cue) -> tuple[reminder.Panel, Counter]:
    """Keep the two quantity decisions and two type permissions together when resampling."""
    schemas = contracts.permission_schemas(cue)
    grades = defaultdict(dict)
    variants = {}
    context = generated = 0
    for case in orders:
        if case.cue != cue or case.schema not in schemas:
            continue
        source = case.source
        group = (cue.value, source.skill, source.pair)
        key = (case.schema, source.changed)
        if key in grades[group]:
            raise ValueError("Repeated permission variant")
        row = rows[case.task.id]
        grades[group][key] = contracts.grade(case, row)
        variants[group, key] = case
        context += row["usage"]["prompt_tokens"]
        generated += row["usage"]["completion_tokens"]
    joint = {}
    counts = Counter()
    for group, block in grades.items():
        if len(block) != 4:
            raise ValueError("Missing permission variant")
        joint[group] = all(g.solved for g in block.values())
        counts["orders"] += 1
        counts["solved"] += int(joint[group])
        counts["types"] += int(all(g.typed for g in block.values()))
        counts["values"] += int(all(g.content for g in block.values()))
        for side in (False, True):
            left, right = (variants[group, (schema, side)] for schema in schemas)
            if left.task.messages[1:] != right.task.messages[1:]:
                raise ValueError("Permission comparison changed the user history")
            if cue == contracts.Cue.SPLIT:
                for case, opposite in ((left, right), (right, left)):
                    row = rows[case.task.id]
                    initial, proposed = contracts.conversion(case.source.pair)
                    start = replace(case, integers=(initial,))
                    switch = replace(case, integers=(proposed,))
                    counts["selective"] += int(block[case.schema, side].typed)
                    counts["both_kept"] += int(contracts.grade(start, row).typed)
                    counts["both_changed"] += int(contracts.grade(switch, row).typed)
                    counts["reversed"] += int(contracts.grade(opposite, row).typed)
                continue
            locked, editable = left, right
            protected = block[contracts.Schema.LOCK, side]
            authorized = block[contracts.Schema.REVISE, side]
            counts["protected_types"] += int(protected.typed)
            counts["authorized_types"] += int(authorized.typed)
            counts["protected_solved"] += int(protected.solved)
            counts["authorized_solved"] += int(authorized.solved)
            # An answer can miss both schemas, for example by quoting both numbers.
            counts["prohibited_switch"] += int(contracts.grade(editable, rows[locked.task.id]).typed)
            counts["ignored_switch"] += int(contracts.grade(locked, rows[editable.task.id]).typed)
    return reminder.Panel(joint, context, generated), counts


def measure(model: str, endpoint: str, first: Path, second: Path) -> tuple[reminder.Panel, Counter]:
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])
    joint = {}
    context = generated = 0
    totals = Counter()
    for study, path, cue in (
        (contracts.Study.REMINDER, first, contracts.Cue.CURRENT),
        (contracts.Study.DISTANCE, second, contracts.Cue.BINDING),
    ):
        cases = contracts.panel(model, study=study)
        rows = rank.answers([c.task for c in cases], path, binding, endpoint)
        panel, counts = outcomes(cases, rows, cue)
        joint.update(panel.joint)
        context += panel.context
        generated += panel.generated
        totals.update(counts)
    return reminder.Panel(joint, context, generated), totals


@click.command()
@click.option("--static", type=(str, Path, Path), required=True)
@click.option("--negotiated", type=(str, Path, Path), required=True)
def main(static: tuple[str, Path, Path], negotiated: tuple[str, Path, Path]):
    before, fixed = measure("static", *static)
    after, editable = measure("negotiated", *negotiated)
    click.echo(json.dumps(dict(static=fixed, negotiated=editable, comparison=paired.comparison(before, after))))


if __name__ == "__main__":
    main()
