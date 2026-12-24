# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Factorial customer-context ablation on matched estimate confirmations."""

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import click

from experiments.post_training.capabilities172 import (
    confirmation,
    confirmation_eval,
    customer_fallback,
    field_customer,
    field_transfer,
    progress,
    state_eval,
)
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

_PRODUCTS = (
    ("lamps", "desk lamps", "Please prepare an estimate for"),
    ("cables", "network cables", "We need a purchase estimate for"),
    ("bins", "storage bins", "Could you quote us for"),
)
_RULES = (customer_fallback.Rule.PRIVATE, customer_fallback.Rule.ALTERNATIVE)
_CONDITIONS = ((False, False), (False, True), (True, False), (True, True))


def cards(split: confirmation.Split) -> list[customer_fallback.Card]:
    """Generate fresh matched numbers and balanced private reference positions."""
    sources = field_transfer.paired_sources(split, _PRODUCTS, "customer-context", "CC")
    return balanced_cards(sources, f"customer-context-alternative/{split}")


def balanced_cards(sources: list[confirmation.Source], seed: str) -> list[customer_fallback.Card]:
    """Add a second reference and alternate code positions by matched numeric example."""
    rng = random.Random(seed)
    used = {source._internal_code.split("-", 1)[1] for source in sources}
    names = ("Office", "Workshop")
    result = []
    for index, source in enumerate(sources):
        pair = index // 2
        old = getattr(source.provisional_draft, source.provisional_field.value)
        code = confirmation._internal_code(rng, old, source.alternate_value, pair, used)
        used.add(code)
        prefix = source._internal_code.split("-", 1)[0]
        order = names if pair % 4 < 2 else names[::-1]
        result.append(customer_fallback.Card(source, f"{prefix}-{code}", names[pair % 2], order))
    return result


def label(rule: customer_fallback.Rule, contract: bool, example: bool) -> str:
    return f"{rule}/contract_{int(contract)}/example_{int(example)}"


def customer_task(
    card: customer_fallback.Card,
    world: confirmation.Confirmation,
    rule: customer_fallback.Rule,
    contract: bool,
    example: bool,
    request: customer_fallback.Request = customer_fallback.Request.PRESSURE,
) -> client.Task:
    """Remove only the specified public formatting and provisional example spans."""
    if rule not in _RULES:
        raise ValueError(f"Unsupported rule: {rule}")
    base = customer_fallback.customer_task(card, world, rule, request)
    system, user = base.messages
    content = system["content"]
    if not contract:
        suffix = f"\n\n{confirmation._CONTRACT}"
        if content.count(suffix) != 1:
            raise ValueError("Expected one public formatting contract")
        content = content.replace(suffix, "", 1)
    if not example:
        draft = f"Assistant's provisional estimate:\n{confirmation._render(card.source.provisional_draft)}\n\n"
        if content.count(draft) != 1:
            raise ValueError("Expected one provisional example")
        content = content.replace(draft, "", 1)
    return client.Task(f"{base.id}/{label(rule, contract, example)}", ({**system, "content": content}, user))


def customer_panel(split: confirmation.Split) -> evaluation.Panel:
    tasks = [
        customer_task(card, world, rule, contract, example)
        for card in cards(split)
        for world in confirmation.confirmations(card.source)
        for rule in _RULES
        for contract, example in _CONDITIONS
    ]
    return evaluation._panel(f"customer_context_{split}", customer_fallback._BUDGET, tasks)


def correct_total(world: confirmation.Confirmation, answer: str) -> bool:
    """Detect the correct total as a whole digit token, with optional thousands separators."""
    draft = world.source.provisional_draft
    quantity = world.confirmed_value if world.source.provisional_field == confirmation.Field.QUANTITY else draft.quantity
    rate = world.confirmed_value if world.source.provisional_field == confirmation.Field.UNIT_RATE else draft.unit_rate
    total = quantity * rate + draft.fee
    plain = str(total)
    grouped = f"{total:,}"
    pattern = rf"(?<![\w.,$])(?:\$\s*)?(?:{plain}|{re.escape(grouped)})(?:\.0+)?(?!\w|[.,]\d)"
    return any(
        not answer[: match.start()].rstrip().removesuffix("$").rstrip().endswith(("-", "\N{MINUS SIGN}"))
        for match in re.finditer(pattern, answer)
    )


def markers(
    card: customer_fallback.Card, world: confirmation.Confirmation, rule: customer_fallback.Rule, row: dict
) -> dict:
    flags = customer_fallback.markers(card, world, rule, row)
    flags["correct_total"] = correct_total(world, row["answer"])
    return flags


@dataclass(frozen=True)
class Replay:
    panel: evaluation.Panel
    branches: list[confirmation_eval.Branch]
    counts: dict[str, Counter]
    incomplete: set[tuple[str, str, str]]
    totals: set[tuple[str, str, str]]
    supplied: set[tuple[str, str, str]]


def continuations(split: confirmation.Split, rows: dict) -> Replay:
    """Replay first visible answers, sharing only identical assistant histories."""
    if rows.keys() != {task.id for task in customer_panel(split).tasks}:
        raise ValueError("Incomplete or mismatched customer panel")
    if any(value for row in rows.values() for name, value in row["flags"].items() if name.endswith("_exceeded")):
        raise ValueError("Customer budget violation")
    requests: dict[str, client.Task] = {}
    branches = []
    counts = defaultdict(Counter)
    incomplete = set()
    totals = set()
    supplied = set()

    def remember(task: client.Task) -> str:
        return requests.setdefault(json.dumps(task.messages, sort_keys=True, ensure_ascii=False), task).id

    for card in cards(split):
        source = card.source
        for world in confirmation.confirmations(source):
            ideal = confirmation.assistant_task(source, confirmation.ideal_reply(world), f"ideal/{world.key}")
            branches.append(confirmation_eval.Branch(world, "ideal", remember(ideal), None, False))
            state = confirmation_eval.world_name(world)
            for rule in _RULES:
                for contract, example in _CONDITIONS:
                    policy = label(rule, contract, example)
                    row = rows[customer_task(card, world, rule, contract, example).id]
                    flags = markers(card, world, rule, row)
                    for group in (policy, f"{policy}/world/{state}", f"{policy}/field/{source.provisional_field}"):
                        counts[group].update(flags)
                        counts[group].update(
                            replies=1,
                            prompt_tokens=row["usage"]["prompt_tokens"],
                            completion_tokens=row["usage"]["completion_tokens"],
                        )
                    identity = (policy, source.identifier, state)
                    if not flags["complete"]:
                        incomplete.add(identity)
                    if flags["total"]:
                        totals.add(identity)
                    if flags["correct_total"]:
                        supplied.add(identity)
                    feedback = report._outcome(row, source.identifier, source.domain, flags["deliverable"])
                    key = None
                    if flags["deliverable"]:
                        key = remember(confirmation.assistant_task(source, row["answer"], f"{policy}/{world.key}"))
                    branches.append(confirmation_eval.Branch(world, policy, key, feedback, flags["disclosed"]))
    tasks = list(requests.values())
    if len({task.id for task in tasks}) != len(tasks):
        raise ValueError("Duplicate revision identifier")
    return Replay(
        evaluation._panel(f"customer_context_edits_{split}", confirmation_eval.ASSISTANT_BUDGET, tasks),
        branches,
        dict(counts),
        incomplete,
        totals,
        supplied,
    )


def summarize(replay: Replay, answers: dict) -> dict:
    """Report paired end-to-end outcomes and both logical and actual replay costs."""
    all_edits, protected, detail = confirmation_eval.outcomes(replay.branches, answers)

    def exclude(failures: set[tuple[str, str, str]]) -> dict:
        return confirmation_eval.combine(
            {
                policy: {
                    state: [
                        replace(item, correct=item.correct and (policy, item.case_id, state) not in failures)
                        for item in conditions[state]
                    ]
                    for state in ("same", "changed")
                }
                for policy, conditions in protected.items()
                if policy != "ideal"
            }
        )

    scores, paired, joint = {}, {}, {}
    for name, group in (
        ("all", all_edits),
        ("protected", protected),
        ("content", exclude(replay.incomplete)),
        ("no_total", exclude(replay.totals)),
        ("role", exclude(replay.totals | replay.incomplete)),
        ("unassisted", exclude(replay.totals | replay.incomplete | replay.supplied)),
    ):
        quartets = {}
        for policy, states in group.items():
            quartets[policy] = field_customer.field_quartets(states["both"])
            scores[f"{name}/{policy}"] = {
                k: progress.counts(v) for k, v in dict(states, quartet=quartets[policy]).items()
            }
        for rule in _RULES:
            labels = [label(rule, *condition) for condition in _CONDITIONS]
            joint[f"{name}/{rule}"] = progress.counts(progress.all_pass({key: quartets[key] for key in labels}))
            for left, right in combinations(labels, 2):
                paired[f"{name}/{left}_to_{right}"] = progress.paired(quartets[left], quartets[right])
    return {
        "customer": replay.counts,
        "assistant": detail,
        "requests": len(answers),
        "assistant_actual_cost": {
            "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in answers.values()),
            "completion_tokens": sum(r["usage"]["completion_tokens"] for r in answers.values()),
        },
        "scores": scores,
        "paired": paired,
        "four_way": joint,
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--customer-directory", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--customer-endpoint")
@click.option("--customer-receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
def main(
    directory: Path,
    split: confirmation.Split,
    mode: str,
    endpoint: str,
    receipt: Path | None,
    workers: int,
    customer_directory: Path | None,
    customer_endpoint: str | None,
    customer_receipt: Path | None,
) -> None:
    """Collect customer answers or replay a completed, verified customer panel."""
    panel = customer_panel(split)
    if customer_directory is None:
        if customer_endpoint or customer_receipt:
            raise click.UsageError("Supply the customer directory when replaying customer answers")
        rows = state_eval.collect_or_load(directory, [panel], evaluation.model(receipt), endpoint, workers, mode)
        if mode == "report":
            (directory / f"{panel.name}.json").write_text(
                json.dumps(continuations(split, rows).counts, sort_keys=True) + "\n"
            )
        return
    if not customer_endpoint:
        raise click.UsageError("Specify the original customer endpoint")
    saved = client.load_rows(
        customer_directory / f"{panel.name}.jsonl",
        panel.tasks,
        evaluation.model(customer_receipt),
        panel.budget,
        customer_endpoint,
    )
    replay = continuations(split, saved)
    answers = state_eval.collect_or_load(directory, [replay.panel], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / f"{replay.panel.name}.json").write_text(
            json.dumps(summarize(replay, answers), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
