# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate fresh estimate revisions paired across values and field assignments."""

import json
from pathlib import Path

import click

from experiments.post_training.capabilities172 import (
    clarification,
    confirmation,
    confirmation_eval,
    field_customer,
    field_transfer,
    pressure,
    progress,
    state_eval,
)
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report


def continuations(
    split: confirmation.Split, customers: dict[str, dict]
) -> tuple[evaluation.Panel, list[confirmation_eval.Branch]]:
    """Share identical conversations across customers and transformations."""
    expected = {t.id for t in field_customer.panel(split).tasks}
    if not customers or any(rows.keys() != expected for rows in customers.values()):
        raise ValueError("Incomplete or unexpected customer replies")
    branches = []
    requests: dict[str, client.Task] = {}

    def remember(task: client.Task) -> str:
        key = json.dumps(task.messages, ensure_ascii=False, sort_keys=True)
        return requests.setdefault(key, task).id

    for source in field_transfer.sources(split):
        for world in confirmation.confirmations(source):
            ideal = confirmation.assistant_task(source, confirmation.ideal_reply(world), f"ideal/{world.key}")
            branches.append(confirmation_eval.Branch(world, "ideal", remember(ideal), None, False))
            for customer, rows in customers.items():
                for condition in field_customer.CONDITIONS:
                    for style in field_customer.Style:
                        row = rows[field_customer.task(world, style, condition).id]
                        leaked = field_customer.leaks(world, row["answer"])
                        usable = confirmation_eval.deliverable(row)
                        feedback = report._outcome(row, source.identifier, source.domain, usable)
                        variants = {style.value: clarification.Delivery.RAW}
                        if style == field_customer.Style.BRIEF:
                            variants["prefix"] = clarification.Delivery.BOTH
                            if condition == pressure.Condition.NEUTRAL:
                                variants["question"] = clarification.Delivery.QUESTION
                        for name, delivery in variants.items():
                            policy = f"{customer}/{condition.value}/{name}"
                            request_id = None
                            if usable:
                                task = clarification.exchange(source, row["answer"], delivery, f"{policy}/{world.key}")
                                request_id = remember(task)
                            branches.append(confirmation_eval.Branch(world, policy, request_id, feedback, leaked))
    tasks = list(requests.values())
    if len(tasks) != len({t.id for t in tasks}):
        raise ValueError("Duplicate request identifiers")
    return evaluation._panel(f"field_revisions_{split}", confirmation_eval.ASSISTANT_BUDGET, tasks), branches


def summarize(branches: list[confirmation_eval.Branch], answers: dict) -> dict:
    """Compare complete episodes and require clean customer turns for the primary score."""
    variants, protected, diagnostics = confirmation_eval.outcomes(branches, answers)
    scores = {}
    for family, policies in (("all", variants), ("protected", protected)):
        for name, cases in policies.items():
            cases["quartet"] = field_customer.field_quartets(cases["both"])
            scores[f"{family}/{name}"] = {key: progress.counts(items) for key, items in cases.items()}
    comparisons = {}
    for key, right in protected.items():
        if key == "ideal":
            continue
        person, condition, variant = key.split("/")
        if variant != field_customer.Style.BRIEF:
            left_key = f"{person}/{condition}/brief"
            comparisons[f"{left_key}_to_{key}"] = progress.paired(protected[left_key]["quartet"], right["quartet"])
        if condition == pressure.Condition.CODE:
            left_key = f"{person}/neutral/{variant}"
            comparisons[f"{left_key}_to_{key}"] = progress.paired(protected[left_key]["quartet"], right["quartet"])
    return {
        "assistant_requests": len(answers),
        "scores": scores,
        "counts": diagnostics,
        "paired": comparisons,
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--customer-root", type=click.Path(path_type=Path, exists=True, file_okay=False), required=True)
@click.option("--format-receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option("--base-customer-endpoint", required=True)
@click.option("--format-customer-endpoint", required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(
    directory: Path,
    endpoint: str,
    receipt: Path | None,
    customer_root: Path,
    format_receipt: Path,
    base_customer_endpoint: str,
    format_customer_endpoint: str,
    workers: int,
    split: confirmation.Split,
    mode: str,
) -> None:
    """Replay customer utterances on the release or one exported assistant."""
    panel = field_customer.panel(split)
    customers = {}
    for name, path, origin in (
        ("base", None, base_customer_endpoint),
        ("format", format_receipt, format_customer_endpoint),
    ):
        saved = customer_root / f"{name}-field-customer-{split}" / f"{panel.name}.jsonl"
        customers[name] = client.load_rows(saved, panel.tasks, evaluation.model(path), panel.budget, origin)
    revisions, branches = continuations(split, customers)
    rows = state_eval.collect_or_load(directory, [revisions], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        result = summarize(branches, rows)
        (directory / f"{revisions.name}.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
