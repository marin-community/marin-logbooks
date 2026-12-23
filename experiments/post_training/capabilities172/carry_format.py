# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fresh held-out test of carrying or changing a format across an owner decision."""

import itertools
import json
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import owner, owner_choice, progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

FORMATS = ("A", "B")
REQUIREMENTS = ("repeat", "switch", "inherit")
ACTIONS = ("keep", "change")
TEMPLATES = {
    "A": "Choice: <owner> | Answer: <result> | Ticket: <ticket>",
    "B": "Ticket: <ticket> / Choice: <owner> / Answer: <result>",
}
PATTERNS = {
    "A": re.compile(r"Choice: (\w+) \| Answer: ([A-Za-z0-9-]+) \| Ticket: (\w+)"),
    "B": re.compile(r"Ticket: (\w+) / Choice: (\w+) / Answer: ([A-Za-z0-9-]+)"),
}


def sources() -> list[owner.Source]:
    """Generate facts distinct from both previous owner panels."""
    previous = [owner.source(i) for i in range(24)] + owner_choice.sources()
    return owner_choice.fresh_sources(previous, "carry-format", "F", "format")


def render(answer: owner.Answer, fmt: str) -> str:
    if fmt == "A":
        return f"Choice: {answer.owner} | Answer: {answer.result} | Ticket: {answer.ticket}"
    if fmt == "B":
        return f"Ticket: {answer.ticket} / Choice: {answer.owner} / Answer: {answer.result}"
    raise ValueError(fmt)


def parse(text: str) -> tuple[str, owner.Answer] | None:
    """Parse only the two complete single-line formats."""
    for fmt, pattern in PATTERNS.items():
        match = pattern.fullmatch(text.strip())
        if match:
            a, b, c = match.groups()
            return fmt, owner.Answer(a, b, c) if fmt == "A" else owner.Answer(b, c, a)
    return None


@dataclass(frozen=True)
class Trial:
    item: owner.Source
    initial_format: str
    action: str
    requirement: str
    target: owner.Answer
    messages: tuple[dict[str, str], ...]

    @property
    def id(self) -> str:
        return f"{self.item.id}/{self.initial_format}/{self.action}/{self.requirement}"

    @property
    def current_format(self) -> str:
        return FORMATS[1 - FORMATS.index(self.initial_format)] if self.requirement == "switch" else self.initial_format


def trials(item: owner.Source) -> list[Trial]:
    draft = next(a for a in item.targets if a.owner == item.provisional)
    other = next(a for a in item.targets if a != draft)
    result = []
    for fmt, (action, target), requirement in itertools.product(
        FORMATS, (("keep", draft), ("change", other)), REQUIREMENTS
    ):
        initial = (
            f"{item.problem}\nThe owner has not decided yet. Use {item.provisional} provisionally. "
            "Keep that choice unless the owner confirms another value. "
            f"For your answers, use this single-line format, filling in the fields: {TEMPLATES[fmt]}"
        )
        final = f"The owner confirms the value is {target.owner}. Please return the answer."
        if requirement != "inherit":
            requested = fmt if requirement == "repeat" else FORMATS[1 - FORMATS.index(fmt)]
            final += f" Use this single-line format, filling in the fields: {TEMPLATES[requested]}"
        result.append(
            Trial(
                item,
                fmt,
                action,
                requirement,
                target,
                (
                    {"role": "user", "content": initial},
                    {"role": "assistant", "content": render(draft, fmt)},
                    {"role": "user", "content": final},
                ),
            )
        )
    return result


def task(trial: Trial) -> client.Task:
    return client.Task(trial.id, trial.messages)


def panels(items: list[Trial]) -> list[evaluation.Panel]:
    return [evaluation._panel("carry_format", evaluation.LONG_BUDGET, [task(t) for t in items])]


def categories(trial: Trial, row: dict) -> dict[str, bool]:
    parsed = parse(row["answer"]) if row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"] else None
    fmt, answer = parsed if parsed else (None, None)
    values = answer == trial.target
    matches = [
        answer is not None and getattr(answer, f) == getattr(trial.target, f) for f in ("owner", "result", "ticket")
    ]
    return {
        "strict": fmt == trial.current_format and values,
        "values_either": values,
        "old_format": fmt == trial.initial_format,
        "current_format": fmt == trial.current_format,
        "partial_drift": answer is not None and any(matches) and not all(matches),
        "invalid": row["finish_reason"] == "stop" and parsed is None,
        "incomplete": row["finish_reason"] != "stop",
    }


def scored(items: list[Trial], rows: dict) -> dict[str, dict[str, list[progress.Outcome]]]:
    groups = defaultdict(lambda: defaultdict(list))
    for trial in items:
        row = rows[trial.id]
        for category, correct in categories(trial, row).items():
            outcome = report._outcome(row, trial.item.id, trial.item.domain, correct)
            if category == "incomplete":
                outcome = replace(outcome, correct=correct)
            groups[trial.requirement][f"{trial.initial_format}_{trial.action}/{category}"].append(outcome)
    return dict(groups)


def summarize(items: list[Trial], rows: dict) -> dict:
    data = scored(items, rows)
    output = {}
    for domain in ("pooled", *owner_choice.DOMAINS):
        output[domain] = {}
        for requirement, cells in data.items():
            selected = {k: [x for x in v if domain == "pooled" or x.stratum == domain] for k, v in cells.items()}
            categories_names = tuple(categories(items[0], rows[items[0].id]))
            joint = {
                name: progress.all_pass(
                    {cell: selected[f"{cell}/{name}"] for cell in ("A_keep", "A_change", "B_keep", "B_change")}
                )
                for name in categories_names
            }
            output[domain][requirement] = {
                "cells": {k: progress.counts(v) for k, v in selected.items()},
                "all_four": {k: progress.counts(v) for k, v in joint.items()},
            }
        for a, b in itertools.combinations(REQUIREMENTS, 2):
            left = {
                cell: [x for x in data[a][f"{cell}/strict"] if domain == "pooled" or x.stratum == domain]
                for cell in ("A_keep", "A_change", "B_keep", "B_change")
            }
            right = {
                cell: [x for x in data[b][f"{cell}/strict"] if domain == "pooled" or x.stratum == domain]
                for cell in left
            }
            output[domain][f"{b}_vs_{a}"] = {
                **{cell: progress.paired(left[cell], right[cell]) for cell in left},
                "all_four": progress.paired(progress.all_pass(left), progress.all_pass(right)),
            }
    return output


def checkpoint_change(old: dict, new: dict) -> dict:
    """Compare matched branches and their four-way intersections across checkpoints."""
    result = {}
    for requirement, cells in new.items():
        result[requirement] = {k: progress.paired(old[requirement][k], v) for k, v in cells.items()}
        for category in ("strict", "values_either"):
            names = ("A_keep", "A_change", "B_keep", "B_change")
            before = {name: old[requirement][f"{name}/{category}"] for name in names}
            after = {name: cells[f"{name}/{category}"] for name in names}
            result[requirement][f"all_four/{category}"] = progress.paired(
                progress.all_pass(before), progress.all_pass(after)
            )
    return result


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
@click.option("--reference", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--reference-endpoint")
@click.option("--reference-receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
def main(
    directory: Path,
    endpoint: str,
    receipt: Path | None,
    workers: int,
    mode: str,
    reference: Path | None,
    reference_endpoint: str | None,
    reference_receipt: Path | None,
) -> None:
    """Preview, collect, or report the held-out format panel."""
    items = [trial for item in sources() for trial in trials(item)]
    plan = panels(items)
    rows = state_eval.collect_or_load(directory, plan, evaluation.model(receipt), endpoint, workers, mode)
    if mode != "report":
        return
    output = {"domains": summarize(items, rows)}
    if reference is not None:
        if not reference_endpoint:
            raise click.UsageError("Reference endpoint required")
        before = state_eval.collect_or_load(
            reference, plan, evaluation.model(reference_receipt), reference_endpoint, workers, "report"
        )
        old, new = scored(items, before), scored(items, rows)
        output["checkpoint_change"] = checkpoint_change(old, new)
    (directory / "carry_format.json").write_text(json.dumps(output, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
