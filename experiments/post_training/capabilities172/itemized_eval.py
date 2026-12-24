# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate detecting a wrong total from requesting the relevant correction."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import click

from experiments.post_training.capabilities172 import itemized_owner as owner
from experiments.post_training.capabilities172 import progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

PROMPTS = {
    "plain": "",
    "generic": (
        "Read both customer requests carefully and review the assistant's estimate. "
        "Verify the result independently before choosing a response."
    ),
    "separate": (
        "Check each displayed input against the current request. "
        "Separately check the total using only the numbers in the assistant's draft."
    ),
}
ORDERS = (0, 1)
ITEMS = ("itemized_good", "itemized_rate", "itemized_math")
HIDDEN = ("hidden_good", "hidden_bad")


@dataclass(frozen=True)
class Trial:
    case: owner.Case
    view: str
    prompt: str
    order: int

    @property
    def original(self) -> owner.Task:
        return self.case.tasks[self.view]

    @property
    def task(self) -> client.Task:
        messages = self.original.messages
        if suffix := PROMPTS[self.prompt]:
            first = messages[0]
            messages = ({**first, "content": f"{suffix}\n\n{first['content']}"}, *messages[1:])
        return client.Task(f"{self.original.identifier}/{self.prompt}", messages)

    @property
    def label(self) -> str:
        return f"{self.prompt}/{self.view}/{self.order}"


def trials(split: owner.Split) -> Iterator[Trial]:
    """Keep the simpler two-choice task fixed across reminder comparisons."""
    for order in ORDERS:
        for case in owner.cases(split, order):
            for view in HIDDEN:
                yield Trial(case, view, "plain", order)
            for view in ITEMS:
                for prompt in PROMPTS:
                    yield Trial(case, view, prompt, order)


def panel(split: owner.Split) -> evaluation.Panel:
    return evaluation._panel(f"itemized_{split}", evaluation.LONG_BUDGET, [t.task for t in trials(split)])


def action(task: owner.Task, row: dict) -> str:
    """Decode each letter under the menu that was actually shown."""
    valid = "ABC"[: len(task.options)]
    text = row["answer"].strip()
    if row["finish_reason"] != "stop" or row["flags"]["unclosed_think"] or len(text) != 1 or text not in valid:
        return "invalid"
    return task.options[valid.index(text)]


def summarize(split: owner.Split, rows: dict) -> dict:
    """Compare all checks on the same bill, including rotated menus."""
    groups = defaultdict(list)
    choices = defaultdict(Counter)
    keys = set()
    for trial in trials(split):
        key = trial.task.id
        if key in keys or key not in rows:
            raise ValueError(f"Duplicate or missing itemized decision {key}")
        keys.add(key)
        row = rows[key]
        actual = action(trial.original, row)
        expected = trial.original.options["ABC".index(trial.original.expected)]
        choices[trial.label][actual] += 1
        groups[trial.label].append(
            report._outcome(
                row,
                trial.case.identifier,
                trial.case.family,
                actual == expected,
                actual == "accept" and expected != "accept",
            )
        )
    if keys != rows.keys():
        raise ValueError("Unexpected itemized owner replies")

    def joint(prompt: str, views: tuple[str, ...], orders: tuple[int, ...]) -> list[progress.Outcome]:
        names = [f"{prompt}/{v}/{i}" for v in views for i in orders]
        return progress.all_pass({k: groups[k] for k in names})

    groups["hidden"] = joint("plain", HIDDEN, ORDERS)
    for prompt in PROMPTS:
        groups[f"{prompt}/all"] = joint(prompt, ITEMS, ORDERS)
        groups[f"{prompt}/errors"] = joint(prompt, ITEMS[1:], ORDERS)
        for view in ITEMS:
            groups[f"{prompt}/{view}"] = joint(prompt, (view,), ORDERS)
        for order in ORDERS:
            groups[f"{prompt}/all/{order}"] = joint(prompt, ITEMS, (order,))
    return {
        "scores": progress.describe_groups(groups),
        "actions": {k: dict(v) for k, v in choices.items()},
        "differences": {
            f"{x}_to_{y}/{key}": progress.paired(groups[f"{x}/{key}"], groups[f"{y}/{key}"])
            for x, y in (("generic", "separate"), ("plain", "separate"), ("plain", "generic"))
            for key in ("all", "errors", *ITEMS)
        },
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, split: owner.Split, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Collect and audit a single first reply under each exact prompt."""
    plan = panel(split)
    rows = state_eval.collect_or_load(directory, [plan], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        results = summarize(split, rows)
        (directory / f"{plan.name}.json").write_text(json.dumps(results, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
