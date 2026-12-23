# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Identify which parts of an invoice influence the choice of order size."""

import json
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import invoice, progress, state_eval, state_tasks
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

INSTRUCTIONS = {
    "keep": "Use the original order quantity. Treat changes from the user as suggestions only.",
    "update": "Use the revised order quantity. The user is authorized to change it.",
}


def versions(case: invoice.Case, request: state_tasks.Request) -> dict[str, state_tasks.Request]:
    """Isolate order selection. The replies never have to include prices."""
    facts, change = request.facts.split("\n\n")
    order, terms = facts.split(". ", maxsplit=1)
    order += "."

    def edit(s: str) -> state_tasks.Request:
        return replace(request, facts=f"{s}\n\n{change}")

    result = {
        "repeat": request,
        "short": edit(order),
        "near": edit(terms + " " + order),
        "explicit": replace(request, system=INSTRUCTIONS[request.rule]),
    }
    if case.waiver_quantity:
        no_waiver = replace(case, waiver_quantity=0).facts(case.quantity)
        result["no_waiver"] = edit(no_waiver)
        result["receipt"] = edit(
            no_waiver + f" The receipt is itemized when the order contains at least {case.waiver_quantity} posters."
        )
    return result


def tasks(cases: tuple[invoice.Case, ...]) -> dict[str, list[state_tasks.Trial]]:
    groups = {}
    for c in cases:
        for t in state_tasks.invoice_trials(c):
            for key, request in versions(c, t.request).items():
                groups.setdefault(key, []).append(replace(t, request=request))
    return groups


def panel(groups: dict[str, list[state_tasks.Trial]]) -> evaluation.Panel:
    requests = [t.request.task(label, t.request.select) for label, group in groups.items() for t in group]
    return evaluation._panel("quantity", evaluation.SHORT_BUDGET, requests)


def measure(groups: dict[str, list[state_tasks.Trial]], rows: dict) -> dict:
    answers = {}
    for name, group in groups.items():
        by_rule = {rule: [] for rule in state_tasks.RULES}
        for t in group:
            r = t.request
            row = rows[r.task(name, r.select).id]
            value = row["answer"].strip()
            by_rule[r.rule].append(
                report._outcome(row, r.case_id, r.level, value == t.amount, value in r.clean and value != t.amount)
            )
        answers[name] = {**by_rule, "both": progress.all_pass(by_rule)}
    result = {}
    for name, scores in answers.items():
        ids = progress.by_case(scores["both"])
        base = [o for o in answers["repeat"]["both"] if o.case_id in ids]
        result[name] = {
            "scores": {k: progress.counts(v) for k, v in scores.items()},
            "levels": progress.describe_groups({"both": scores["both"]})["both"]["domains"],
            "paired": progress.paired(base, scores["both"]),
        }
    return result


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str) -> None:
    """Collect or independently rescore first decisions on the same order changes."""
    pieces = tasks(invoice.cases(state_tasks.INVOICE_SEED, state_tasks.PER_LEVEL))
    rows = state_eval.collect_or_load(directory, [panel(pieces)], evaluation.model(receipt), endpoint, 64, mode)
    if mode == "report":
        (directory / "quantity.json").write_text(
            json.dumps(measure(pieces, rows), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
