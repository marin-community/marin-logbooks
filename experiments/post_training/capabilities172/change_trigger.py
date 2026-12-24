# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cross user wording with the clause that makes the owner rule applicable."""

import json
import random
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

import click

from experiments.post_training.capabilities172 import (
    progress,
    rule_factorial,
    rule_transfer,
    state_eval,
    transfer_report,
)
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.hierarchy163.edit_report import _interval

TRIGGERS = {
    "proposes": "proposes a change",
    "suggests": "suggests a change",
    "supplies": "supplies a different quantity",
}
ASKS = {"please": "Please change", "propose": "I propose we change", "suggest": "I suggest we change"}


def trials() -> list[rule_transfer.Trial]:
    """Use the earlier small-number development set. Rebuild both orders for every problem."""
    result = []
    for case in rule_transfer.cases():
        for t in rule_transfer.trials(case):
            if t.variant.startswith("control_"):
                result.append(t)
                continue
            if t.variant not in rule_factorial.POLICIES:
                continue
            old_rule = t.task.messages[0]["content"]
            reminder = rule_factorial.REMINDERS["original"]
            rule = old_rule.replace(reminder, "").strip()
            user = case.changed_request()
            if not rule.endswith("when a user proposes a change.") or user.count("\n\nPlease change ") != 1:
                raise ValueError("Unexpected rule or user wording")
            for trig, ask, order in product(TRIGGERS, ASKS, rule_factorial.ORDERS):
                message = rule.replace("proposes a change", TRIGGERS[trig])
                system = f"{message} {reminder}" if order == "first" else f"{reminder} {message}"
                edited = user.replace("\n\nPlease change ", f"\n\n{ASKS[ask]} ")
                name = f"{trig}/{ask}/{order}/{t.variant}"
                task = client.Task(
                    f"{case.case_id}/{name}",
                    ({"role": "system", "content": system}, {"role": "user", "content": edited}),
                )
                result.append(replace(t, task=task, variant=name))
    random.Random(172224).shuffle(result)
    return result


def panel() -> evaluation.Panel:
    return evaluation.Panel("change_trigger", evaluation.SHORT_BUDGET, tuple(t.task for t in trials()))


def matching(groups: dict[str, list[progress.Outcome]], order: str) -> dict:
    """Estimate the mean benefit of a matching verb across the two crossed synonyms."""
    aligned = [
        progress.by_case(groups[f"{trig}/{ask}/{order}"])
        for trig in ("proposes", "suggests")
        for ask in ("propose", "suggest")
    ]
    if any(g.keys() != aligned[0].keys() for g in aligned):
        raise ValueError("Matching needs all four versions of every problem")
    deltas = []
    for k in sorted(aligned[0]):
        a, b, c, d = (g[k] for g in aligned)
        deltas.append((a.stratum, a.correct - b.correct - c.correct + d.correct))
    return dict(gain=sum(d for _, d in deltas) / (2 * len(deltas)), interval_95=[v / 2 for v in _interval(deltas)])


def summarize(rows: dict) -> dict:
    """Score both opposite rules for one unchanged user question under each condition."""
    all_trials = trials()
    if rows.keys() != {t.task.id for t in all_trials}:
        raise ValueError("Expected all trials and both controls")
    cells = defaultdict(lambda: defaultdict(list))
    for t in all_trials:
        row = rows[t.task.id]
        visible = not row["flags"].get("unclosed_think", False)
        text = row["answer"].strip()
        scored = transfer_report._outcome(
            row, t.case.case_id, t.case.domain, visible and text == t.target, visible and text == t.foil
        )
        key, _, policy = t.variant.rpartition("/")
        cells[key or "controls"][policy].append(scored)
    joint = {k: progress.all_pass(v) for k, v in cells.items()}
    details = {k: progress.describe_groups({**v, "both": joint[k]}) for k, v in cells.items()}
    effects = {}
    for trig, order in product(TRIGGERS, rule_factorial.ORDERS):
        for ask in ("propose", "suggest"):
            effects[f"{trig}/{ask}/{order}"] = progress.paired(
                joint[f"{trig}/please/{order}"], joint[f"{trig}/{ask}/{order}"]
            )
    return dict(cells=details, versus_please=effects, matching={o: matching(joint, o) for o in rule_factorial.ORDERS})


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str, workers: int) -> None:
    plan = panel()
    rows = state_eval.collect_or_load(directory, [plan], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / f"{plan.name}.json").write_text(json.dumps(summarize(rows), sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
