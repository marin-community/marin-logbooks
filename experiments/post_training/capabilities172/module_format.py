# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure whether explicit output contracts prevent malformed Python answers."""

import asyncio
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report
from experiments.post_training.hierarchy163 import transfer

PROMPTS = {
    "original": "",
    "raw": "Give raw Python source only. Do not include Markdown, backticks, or explanations.",
    "fenced": (
        "Enclose the complete module in one Markdown code block. "
        "Start with ```python on its own line and end with ``` on its own line. No text outside the block."
    ),
}
COMPLETE = re.compile(r"```python\n[^\x60]+\n```")


@dataclass(frozen=True)
class Grade:
    correct: bool
    contract: bool
    stray_line: bool
    after_removal: bool


def grade(case: transfer.TransferCase, mode: str, answer: str) -> Grade:
    """Use the bounded expression grader, never running generated code."""
    source = answer.strip()
    correct = transfer.grade(case, source)["correct"]
    prefix, _, last = source.rpartition("\n")
    stray = bool(prefix) and "`" not in prefix and last == "```"
    shape = {"original": True, "raw": "`" not in source, "fenced": COMPLETE.fullmatch(source) is not None}
    modified = transfer.grade(case, prefix)["correct"] if stray else correct
    return Grade(correct, correct and shape[mode], stray, modified)


def panel() -> evaluation.Panel:
    tasks = []
    for case in transfer.cases("program"):
        for mode, instruction in PROMPTS.items():
            text = case.messages[0]["content"]
            if instruction:
                stem, original = text.split("\n\n", 1)
                text = f"{stem} {instruction}\n\n{original}"
            tasks.append(client.Task(f"{case.case_id}/{mode}", ({"role": "user", "content": text},)))
    return evaluation._panel("modules", evaluation.SHORT_BUDGET, tasks)


def summarize(rows: dict) -> dict:
    metrics = defaultdict(Counter)
    by_contract = defaultdict(list)
    for case in transfer.cases("program"):
        for mode in PROMPTS:
            row = rows[f"{case.case_id}/{mode}"]
            check = grade(case, mode, row["answer"])
            stop = row["finish_reason"] == "stop"
            metrics[mode].update(
                {
                    "original_grade": int(stop and check.correct),
                    "stray_closer": int(stop and check.stray_line),
                    "after_removal": int(stop and check.after_removal),
                }
            )
            by_contract[mode].append(report._outcome(row, case.case_id, case.domain, check.contract))
    return {
        "formats": dict(metrics),
        "scores": {k: progress.counts(v) for k, v in by_contract.items()},
        "change": {k: progress.paired(by_contract["original"], by_contract[k]) for k in ("raw", "fenced")},
        "both_explicit": progress.counts(progress.all_pass({k: by_contract[k] for k in ("raw", "fenced")})),
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str) -> None:
    """Collect the controlled triplets or verify and grade their visible replies."""
    plan = panel()
    binding = evaluation.model(receipt)
    click.echo(f"{plan.name} {len(plan.tasks)} {client._panel_identity(plan.tasks,binding,plan.budget,endpoint)}")
    rows = client.load_rows(directory / "modules.jsonl", plan.tasks, binding, plan.budget, endpoint)
    if mode == "collect":
        asyncio.run(evaluation.run([plan], binding, endpoint, directory, 72))
    if mode == "report":
        if len(rows) != len(plan.tasks):
            raise ValueError("Incomplete program control")
        (directory / "modules.json").write_text(json.dumps(summarize(rows), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
