# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare rule practice on opposing decisions across eight phrasings per problem."""

import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress, replication, rule_factorial
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation


def paired_decisions(rows: dict) -> dict[str, list[progress.Outcome]]:
    """Require both decisions on each fixed user request in a given phrasing."""
    trials = rule_factorial.trials()
    controls = rule_factorial.controls()
    if rows.keys() != {t.task.id for t in (*trials, *controls)}:
        raise ValueError("Expected all decisions and both calculations on each problem")
    groups = defaultdict(lambda: defaultdict(list))
    for trial in (*trials, *controls):
        key = "/".join((trial.wording, trial.reminder, trial.order))
        groups[key][trial.policy].append(rule_factorial.outcome(trial, rows[trial.task.id]))
    return {key: progress.all_pass(variants) for key, variants in groups.items()}


def compare(left: dict, right: dict) -> dict:
    """Resample whole cases by domain, preserving repeated measures and opposite rules."""
    before, after = paired_decisions(left), paired_decisions(right)
    forms = [
        "/".join(parts) for parts in product(rule_factorial.WORDINGS, rule_factorial.REMINDERS, rule_factorial.ORDERS)
    ]

    def panels(source: dict[str, list[progress.Outcome]], domains: tuple[str, ...]) -> list[list[progress.Outcome]]:
        return [[item for item in source[form] if item.stratum in domains] for form in forms]

    def every(source: dict[str, list[progress.Outcome]]) -> list[progress.Outcome]:
        return progress.all_pass({form: source[form] for form in forms})

    other_domains = tuple(domain for domain in rule_factorial.DOMAINS if domain != "assembly")
    control = "control/control/control"
    return {
        "forms": {form: progress.paired(before[form], after[form]) for form in forms},
        "mean": replication.contrast(panels(before, rule_factorial.DOMAINS), panels(after, rule_factorial.DOMAINS)),
        "without_assembly": replication.contrast(panels(before, other_domains), panels(after, other_domains)),
        "every_form": progress.paired(every(before), every(after)),
        "direct": progress.paired(before[control], after[control]),
    }


def read(specification: tuple[str, str, str]) -> dict:
    endpoint, receipt, directory = specification
    plan = rule_factorial.panel()
    binding = evaluation.model(None if receipt == "release" else Path(receipt))
    return client.load_rows(Path(directory) / f"{plan.name}.jsonl", plan.tasks, binding, plan.budget, endpoint)


@click.command()
@click.option("--left", type=(str, str, str), required=True, metavar="ENDPOINT RECEIPT DIRECTORY")
@click.option("--right", type=(str, str, str), required=True, metavar="ENDPOINT RECEIPT DIRECTORY")
def main(left: tuple[str, str, str], right: tuple[str, str, str]) -> None:
    click.echo(json.dumps(compare(read(left), read(right)), allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
