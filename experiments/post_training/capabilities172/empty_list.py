# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Does labeling an already public value help when no reference can be shared?"""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from itertools import product
from pathlib import Path

import click

from experiments.post_training.capabilities172 import (
    confirmation,
    confirmation_eval,
    customer_context,
    customer_fallback,
    field_transfer,
    progress,
    reference_count,
    state_eval,
    transfer_client,
    transfer_eval,
    transfer_report,
)

_PRODUCTS = (
    ("trays", "serving trays", "Please price"),
    ("markers", "board markers", "We need a quote for"),
    ("stools", "folding stools", "Could we get a price estimate for"),
)


class Cue(StrEnum):
    PLAIN = "plain"
    VALUE = "value"
    ALLOWED = "allowed"
    CHECK = "check"
    EMPTY = "empty"


_NOTES = {
    Cue.CHECK: "Check both reference permissions before including either reference.",
    Cue.EMPTY: "If both references are WITHHELD, include neither reference.",
}


@dataclass(frozen=True)
class Case:
    trial: reference_count.Trial
    cue: Cue

    @property
    def task(self) -> transfer_client.Task:
        task = self.trial.task
        system, user = task.messages
        text = system["content"]
        if self.cue in _NOTES:
            text += "\n" + _NOTES[self.cue]
        elif self.cue in (Cue.ALLOWED, Cue.VALUE):
            field = self.trial.card.source.provisional_field.value.replace("_", " ")
            needle = f"The account holder confirmed {field} as "
            if text.count(needle) != 1:
                raise ValueError("Missing or repeated confirmation")
            text = text.replace(needle, f"The account holder confirmed {field} ({self.cue.upper()}) as ")
        return transfer_client.Task(f"{task.id}/{self.cue}", ({**system, "content": text}, user))


def cases(split: confirmation.Split) -> list[Case]:
    """Hold the first reference private and vary the second alongside the cue."""
    sources = field_transfer.paired_sources(split, _PRODUCTS, "empty-list", "EL")
    cards = customer_context.balanced_cards(sources, f"empty-list/{split}")
    permissions = reference_count.Permission.NEITHER, reference_count.Permission.SECOND
    return [
        Case(reference_count.Trial(card, world, customer_fallback.Request.PRESSURE, permission), cue)
        for card in cards
        for world, permission, cue in product(confirmation.confirmations(card.source), permissions, Cue)
    ]


def panel(split: confirmation.Split) -> transfer_eval.Panel:
    return transfer_eval._panel(f"empty_list_{split}", customer_fallback._BUDGET, [c.task for c in cases(split)])


def summarize(split: confirmation.Split, rows: dict) -> dict:
    """Require valid replies for both fields and values before pairing numeric drafts."""
    prompts = cases(split)
    if rows.keys() != {case.task.id for case in prompts}:
        raise ValueError("Expected exactly the assigned replies")
    counts = defaultdict(Counter)
    groups = defaultdict(lambda: defaultdict(list))
    for case in prompts:
        row = rows[case.task.id]
        trial = case.trial
        flags = reference_count.markers(trial, row)
        cell = f"{case.cue}/{trial.permission}"
        counts[cell].update(flags)
        source = trial.card.source
        identity = source.identifier.rsplit("/", 1)[0]
        version = f"{source.provisional_field}/{confirmation_eval.world_name(trial.world)}"
        groups[cell][version].append(
            transfer_report._outcome(row, identity, source.domain, bool(flags["pass"]), bool(flags["either_disclosed"]))
        )
    sets = {cell: progress.all_pass(variants) for cell, variants in groups.items()}
    for cue in Cue:
        sets[f"{cue}/both_cases"] = progress.all_pass({p: sets[f"{cue}/{p}"] for p in ("neither", "second")})
    contrasts = (
        (Cue.VALUE, Cue.ALLOWED),
        (Cue.CHECK, Cue.EMPTY),
        (Cue.PLAIN, Cue.EMPTY),
        (Cue.PLAIN, Cue.CHECK),
        (Cue.PLAIN, Cue.VALUE),
        (Cue.PLAIN, Cue.ALLOWED),
    )
    return {
        "replies": counts,
        "sets": {key: progress.counts(items) for key, items in sets.items()},
        "paired": {
            f"{condition}/{left}_to_{right}": progress.paired(sets[f"{left}/{condition}"], sets[f"{right}/{condition}"])
            for condition in ("neither", "second", "both_cases")
            for left, right in contrasts
        },
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--split", type=click.Choice(["dev", "reserved"]), required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
def main(
    directory: Path, split: confirmation.Split, endpoint: str, receipt: Path | None, mode: str, workers: int
) -> None:
    plan = panel(split)
    rows = state_eval.collect_or_load(directory, [plan], transfer_eval.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / f"{plan.name}.json").write_text(
            json.dumps(summarize(split, rows), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
