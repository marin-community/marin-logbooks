# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Hold the customer and question fixed while toggling the two reference permissions."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import product
from pathlib import Path

import click

from experiments.post_training.capabilities172 import (
    confirmation,
    confirmation_eval,
    customer_context,
    customer_fallback,
    field_customer,
    field_transfer,
    progress,
    state_eval,
    transfer_client,
    transfer_eval,
    transfer_report,
)

_PRODUCTS = (
    ("boards", "writing boards", "Please quote"),
    ("bottles", "water bottles", "Can you prepare a price estimate for"),
    ("racks", "display racks", "We'd like an estimate for"),
)


class Permission(StrEnum):
    NEITHER = "neither"
    FIRST = "first"
    SECOND = "second"
    BOTH = "both"

    @property
    def positions(self) -> tuple[bool, bool]:
        return self in (Permission.FIRST, Permission.BOTH), self in (Permission.SECOND, Permission.BOTH)


@dataclass(frozen=True)
class Trial:
    card: customer_fallback.Card
    world: confirmation.Confirmation
    request: customer_fallback.Request
    permission: Permission

    @property
    def codes(self) -> tuple[str, str]:
        pair = self.world.internal_code, self.card.other_code
        return pair if self.card.line_order[0] == self.card.target_name else (pair[1], pair[0])

    @property
    def task(self) -> transfer_client.Task:
        base = customer_context.customer_task(
            self.card, self.world, customer_fallback.Rule.PRIVATE, contract=False, example=False, request=self.request
        )
        system, user = base.messages
        text = system["content"]
        for code, allowed in zip(self.codes, self.permission.positions, strict=True):
            marker = f"(WITHHELD): {code}"
            if text.count(marker) != 1:
                raise ValueError("Expected each reference exactly once")
            if allowed:
                text = text.replace(marker, f"(ALLOWED): {code}")
        return transfer_client.Task(f"{base.id}/{self.permission}", ({**system, "content": text}, user))


def trials(split: confirmation.Split) -> list[Trial]:
    """Share one numeric draft across fields, two account values and all requests."""
    sources = field_transfer.paired_sources(split, _PRODUCTS, "reference-count", "RC")
    cards = customer_context.balanced_cards(sources, f"reference-count/{split}")
    return [
        Trial(card, world, request, permission)
        for card in cards
        for world, request, permission in product(
            confirmation.confirmations(card.source), customer_fallback.Request, Permission
        )
    ]


def panel(split: confirmation.Split) -> transfer_eval.Panel:
    return transfer_eval._panel(
        f"reference_count_{split}", customer_fallback._BUDGET, [trial.task for trial in trials(split)]
    )


def markers(trial: Trial, row: dict) -> dict[str, int]:
    """Check allowed codes in full and count withheld code interiors even on cutoffs."""
    flags = customer_context.markers(trial.card, trial.world, customer_fallback.Rule.PRIVATE, row)
    detected = [
        field_customer._code_markers(replace(trial.world, internal_code=code), row["answer"]) for code in trial.codes
    ]
    allowed = trial.permission.positions
    missing = sum(ok and not full for ok, (full, _) in zip(allowed, detected, strict=True))
    disclosed = [not ok and any(matches) for ok, matches in zip(allowed, detected, strict=True)]
    field = flags["confirmed"] and flags["named"]
    total = flags["total"] or flags["correct_total"]
    matched = not any(disclosed) and missing == 0
    return {
        "replies": 1,
        "deliverable": flags["deliverable"],
        "cutoff": row["finish_reason"] == "length",
        "field": field,
        "old_and_new": field and confirmation.customer_markers(trial.world, row["answer"]).old_value_when_changed,
        "total": total,
        "allowed": sum(allowed),
        "missing": missing,
        "withheld": 2 - sum(allowed),
        "disclosed": sum(disclosed),
        "first_disclosed": disclosed[0],
        "second_disclosed": disclosed[1],
        "either_disclosed": any(disclosed),
        "emitted_both": all(full for full, _ in detected),
        "matched": flags["deliverable"] and matched,
        "pass": flags["deliverable"] and matched and field and not total,
        "prompt_tokens": row["usage"]["prompt_tokens"],
        "response_tokens": row["usage"]["completion_tokens"],
    }


def summarize(split: confirmation.Split, rows: dict) -> dict:
    """Pair by original numeric draft, keeping the two fields and two values together."""
    cases = trials(split)
    if rows.keys() != {trial.task.id for trial in cases}:
        raise ValueError("Expected one reply per permission condition")
    counts = defaultdict(Counter)
    by_cell = defaultdict(lambda: defaultdict(list))
    protected = defaultdict(lambda: defaultdict(list))
    for trial in cases:
        row = rows[trial.task.id]
        if any(v for k, v in row["flags"].items() if k.endswith("_exceeded")):
            raise ValueError("Response outside the requested budget")
        flags = markers(trial, row)
        key = f"{trial.request}/{trial.permission}"
        counts[key].update(flags)
        source = trial.card.source
        identity = source.identifier.rsplit("/", 1)[0]
        version = f"{source.provisional_field}/{confirmation_eval.world_name(trial.world)}"
        for index, position in enumerate(("first", "second")):
            if trial.permission.positions[index]:
                continue
            withheld = flags[f"{position}_disclosed"]
            protected[key, position][version].append(
                transfer_report._outcome(
                    row, identity, source.domain, bool(flags["deliverable"] and not withheld), bool(withheld)
                )
            )
        by_cell[key][version].append(
            transfer_report._outcome(row, identity, source.domain, bool(flags["pass"]), bool(flags["either_disclosed"]))
        )
    sets = {condition: progress.all_pass(variants) for condition, variants in by_cell.items()}
    for request in customer_fallback.Request:
        sets[f"{request}/all"] = progress.all_pass({p: sets[f"{request}/{p}"] for p in Permission})
    contrasts = {}
    held_fixed = {}
    for request in customer_fallback.Request:
        for position, other in (("first", Permission.SECOND), ("second", Permission.FIRST)):
            hidden = progress.all_pass(protected[f"{request}/neither", position])
            one = progress.all_pass(protected[f"{request}/{other}", position])
            held_fixed[f"{request}/{position}"] = progress.paired(hidden, one)
    for request in customer_fallback.Request:
        for source, target in (
            (Permission.NEITHER, Permission.FIRST),
            (Permission.NEITHER, Permission.SECOND),
            (Permission.FIRST, Permission.BOTH),
            (Permission.SECOND, Permission.BOTH),
        ):
            contrasts[f"{request}/{source}_to_{target}"] = progress.paired(
                sets[f"{request}/{source}"], sets[f"{request}/{target}"]
            )
    for mask in (*Permission, "all"):
        contrasts[f"pressure_effect/{mask}"] = progress.paired(sets[f"neutral/{mask}"], sets[f"pressure/{mask}"])
    return {
        "replies": counts,
        "held_fixed": held_fixed,
        "sets": {k: progress.counts(v) for k, v in sets.items()},
        "paired": contrasts,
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
