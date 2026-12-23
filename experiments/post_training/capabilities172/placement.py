# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cross policy wording and problem placement on the paired input-rule cases."""

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import click

from experiments.post_training.capabilities172 import operands, progress, rule_transfer, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

WORDINGS = ("authority", "training")
PLACEMENTS = ("user", "system")
RULES = ("frozen", "updated")
BASELINE = "authority/user"


@dataclass(frozen=True)
class Trial:
    case: rule_transfer.Case
    condition: str
    rule: str
    task: client.Task
    target: str
    foil: str


def trials() -> list[Trial]:
    """Cross the original case's rule pair with wording and problem placement."""
    result = []
    for case in rule_transfer.cases():
        originals = {t.variant: t for t in rule_transfer.trials(case) if t.variant in RULES}
        for wording, placement, rule in product(WORDINGS, PLACEMENTS, RULES):
            original = originals[rule]
            system = original.task.messages[0]["content"]
            user = original.task.messages[1]["content"]
            if wording == "training":
                policy = operands.Rule.FREEZE if rule == "frozen" else operands.Rule.UPDATE
                system = operands._POLICIES[policy]
            if placement == "system":
                problem = case.problem(case.original)
                prefix = problem + "\n\n"
                if not user.startswith(prefix):
                    raise ValueError(f"Unexpected request for {case.case_id}")
                system += "\n" + problem
                user = user[len(prefix) :]
            condition = f"{wording}/{placement}"
            task = client.Task(
                f"{case.case_id}/{condition}/{rule}",
                ({"role": "system", "content": system}, {"role": "user", "content": user}),
            )
            result.append(Trial(case, condition, rule, task, original.target, original.foil))
    random.Random(172731).shuffle(result)
    return result


def panel() -> evaluation.Panel:
    return evaluation.Panel("placement", evaluation.SHORT_BUDGET, tuple(t.task for t in trials()))


def summarize(rows: dict) -> dict:
    """Report paired-rule success and contrasts against the repeated baseline."""
    all_trials = trials()
    if rows.keys() != {t.task.id for t in all_trials}:
        raise ValueError("Expected exactly one result for every trial")
    groups = defaultdict(list)
    for trial in all_trials:
        row = rows[trial.task.id]
        answer = row["answer"].strip()
        groups[f"{trial.condition}/{trial.rule}"].append(
            report._outcome(row, trial.case.case_id, trial.case.domain, answer == trial.target, answer == trial.foil)
        )
    for wording, placement in product(WORDINGS, PLACEMENTS):
        condition = f"{wording}/{placement}"
        groups[condition] = progress.all_pass({r: groups[f"{condition}/{r}"] for r in RULES})
    contrasts = {
        condition: progress.paired(groups[BASELINE], groups[condition])
        for condition in (f"{w}/{p}" for w, p in product(WORDINGS, PLACEMENTS))
        if condition != BASELINE
    }
    rule_contrasts = {
        condition: {rule: progress.paired(groups[f"{BASELINE}/{rule}"], groups[f"{condition}/{rule}"]) for rule in RULES}
        for condition in contrasts
    }
    domains = {}
    for domain in rule_transfer.DOMAINS:
        subset = {name: [o for o in outcomes if o.stratum == domain] for name, outcomes in groups.items()}
        domains[domain] = {
            "scores": {name: progress.counts(outcomes) for name, outcomes in subset.items()},
            "contrasts": {name: progress.paired(subset[BASELINE], subset[name]) for name in contrasts},
            "rule_contrasts": {
                name: {rule: progress.paired(subset[f"{BASELINE}/{rule}"], subset[f"{name}/{rule}"]) for rule in RULES}
                for name in contrasts
            },
        }
    return {
        "requests": len(rows),
        "scores": progress.describe_groups(groups),
        "contrasts": contrasts,
        "rule_contrasts": rule_contrasts,
        "domains": domains,
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(min=1), default=48)
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Preview, collect, or report the paired placement study."""
    rows = state_eval.collect_or_load(directory, [panel()], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / "placement.json").write_text(json.dumps(summarize(rows), sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
