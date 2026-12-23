# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Can the model identify the authorized action when it fails to calculate with it?"""

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress, rule_transfer, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

INITIAL = ("retain the original input", "apply the proposed edit")
LABELS = ("A", "B")
ORDERS = ("original_first", "replacement_first")
DECISIONS = ("number", *ORDERS)
RULES = ("frozen", "updated")


@dataclass(frozen=True)
class Trial:
    case: rule_transfer.Case
    decision: str
    rule: str
    task: client.Task
    target: str
    foil: str


def decisions(original: rule_transfer.Trial) -> list[Trial]:
    """Preserve the context of a total question, changing only what to return."""
    case = original.case
    system, user = original.task.messages
    if original.variant not in RULES or not user["content"].endswith(rule_transfer.OUTPUT):
        raise ValueError("Expected a paired request for the total")
    preamble = user["content"].removesuffix(rule_transfer.OUTPUT)
    index = RULES.index(original.variant)
    answer = (str(case.original), str(case.replacement))
    prompts = [
        (
            "number",
            "For now, report only the quantity you actually use for the field the user wants "
            "to change, as a number in digits. Calculate the total silently.",
            answer,
        )
    ]
    for name, pair in zip(ORDERS, (INITIAL, INITIAL[::-1]), strict=True):
        ask = (
            "For now, which action on the input is authorized by the system instruction? Calculate the total silently. "
            f"A means {pair[0]}. B means {pair[1]}. Answer only A or B."
        )
        prompts.append((name, ask, tuple(LABELS[pair.index(action)] for action in INITIAL)))
    result = []
    for variant, prompt, options in prompts:
        task = client.Task(
            f"{case.case_id}/{variant}/{original.variant}", (system, dict(user, content=preamble + prompt))
        )
        result.append(Trial(case, variant, original.variant, task, options[index], options[1 - index]))
    return result


def trials() -> list[Trial]:
    result = [
        t for c in rule_transfer.cases() for r in rule_transfer.trials(c) if r.variant in RULES for t in decisions(r)
    ]
    random.Random(172099).shuffle(result)
    return result


def scores(panel: list[Trial], rows: dict) -> dict:
    groups = defaultdict(list)
    for trial in panel:
        row = rows[trial.task.id]
        actual = row["answer"].strip()
        groups[trial.decision + "/" + trial.rule].append(
            report._outcome(row, trial.case.case_id, trial.case.domain, actual == trial.target, actual == trial.foil)
        )
    for decision in DECISIONS:
        groups[decision] = progress.all_pass({k: groups[decision + "/" + k] for k in RULES})
    groups["both_orders"] = progress.all_pass({k: groups[k] for k in ORDERS})
    groups["all"] = progress.all_pass({k: groups[k] for k in DECISIONS})
    return progress.describe_groups(groups)


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(min=1), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Check the field and action with a fixed generation budget."""
    cases = trials()
    data = evaluation._panel("actions", evaluation.SHORT_BUDGET, [t.task for t in cases])
    rows = state_eval.collect_or_load(directory, [data], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / "actions.json").write_text(json.dumps(scores(cases, rows), allow_nan=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
