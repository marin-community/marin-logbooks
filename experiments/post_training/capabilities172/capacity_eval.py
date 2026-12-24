# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test a decision reminder on derived plans, with direct calculations as controls."""

import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import click

from experiments.post_training.capabilities172 import capacity_history as history
from experiments.post_training.capabilities172 import one_call, progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

Split = Literal["dev", "reserved"]
PROMPTS = {
    "direct": "",
    "generic": one_call.PROMPTS["control"],
    "decision": one_call.PROMPTS["primary"],
    "reference": (
        "Determine the reference point separately for each field. "
        "Keep the latest confirmed value of any field that the request leaves unchanged."
    ),
}
BRANCHES = ("keep_a", "change_a", "keep_b", "change_b")
CONTROLS = ("calc_keep", "calc_change")
JOINT = {
    "keep": ("keep_a", "keep_b"),
    "change": ("change_a", "change_b"),
    "first": ("keep_a", "change_a"),
    "second": ("keep_b", "change_b"),
    "all": BRANCHES,
}
CONTRASTS = (("generic", "decision"), ("direct", "decision"), ("generic", "reference"), ("direct", "generic"))


@dataclass(frozen=True)
class Trial:
    case: history.Case
    branch: str
    prompt: str

    @property
    def label(self) -> str:
        return f"{self.prompt}/{self.branch}"

    @property
    def task(self) -> client.Task:
        original = self.case.tasks[self.branch]
        messages = original.messages
        suffix = PROMPTS[self.prompt]
        if suffix:
            last = messages[-1]
            messages = (*messages[:-1], {**last, "content": f"{last['content']} {suffix}"})
        return client.Task(f"{original.identifier}/{self.prompt}", messages)


def trials(split: Split) -> Iterator[Trial]:
    for case in history.cases(split):
        for control in CONTROLS:
            yield Trial(case, control, "direct")
        for branch in BRANCHES:
            for prompt in PROMPTS:
                yield Trial(case, branch, prompt)


def panel(split: Split) -> evaluation.Panel:
    tasks = [trial.task for trial in trials(split)]
    random.Random(f"plan-revisions-v1-{split}").shuffle(tasks)
    return evaluation._panel(f"capacity_{split}", evaluation.LONG_BUDGET, tasks)


def measures(split: Split, rows: dict) -> tuple[report.Suite, dict[str, Counter]]:
    """Score paired policy reversals and count exact answers from the wrong revision."""
    details = defaultdict(Counter)
    groups = defaultdict(list)
    used = set()
    for trial in trials(split):
        key = trial.task.id
        if key in used or key not in rows:
            raise ValueError(f"Repeated or missing planning reply at {key}")
        used.add(key)
        row = rows[key]
        source = trial.case.tasks[trial.branch]
        eligible = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
        visible = row["answer"].strip() if eligible else ""
        matched = {name: visible == str(value) for name, value in source.foils.items()}
        correct = visible == str(source.answer)
        groups[trial.label].append(
            report._outcome(row, trial.case.identifier, trial.case.family, correct, matched["opposite"])
        )
        details[trial.label].update(matched)
        details[trial.label].update(
            eligible=eligible,
            other=eligible and not correct and not any(matched.values()),
        )
    if used != rows.keys():
        raise ValueError("Unexpected planning replies")
    groups["calculations"] = progress.all_pass({k: groups[f"direct/{k}"] for k in CONTROLS})
    for prompt in PROMPTS:
        for name, branches in JOINT.items():
            groups[f"{prompt}/{name}"] = progress.all_pass({k: groups[f"{prompt}/{k}"] for k in branches})
        groups[f"{prompt}/with_calculations"] = progress.all_pass(
            {"control": groups["calculations"], "policy": groups[f"{prompt}/all"]}
        )
    return dict(groups), dict(details)


def summarize(split: Split, rows: dict) -> dict:
    groups, details = measures(split, rows)
    return {
        "scores": progress.describe_groups(groups),
        "details": details,
        "changes": {
            f"{left}_to_{right}/{name}": progress.paired(groups[f"{left}/{name}"], groups[f"{right}/{name}"])
            for left, right in CONTRASTS
            for name in (*JOINT, "with_calculations")
        },
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, split: Split, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Collect one complete, bound first-answer panel."""
    plan = panel(split)
    rows = state_eval.collect_or_load(directory, [plan], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        result = summarize(split, rows)
        (directory / f"{plan.name}.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
