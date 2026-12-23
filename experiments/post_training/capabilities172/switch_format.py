# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Post-hoc format-switch mechanism analysis, using an existing owner-choice panel."""

import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import click

from experiments.post_training.capabilities172 import owner_choice, progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

HISTORIES = ("original", "no_format", "prose")
INSTRUCTIONS = ("plain", "replace")
CELLS = tuple(f"{history}_{instruction}" for history in HISTORIES for instruction in INSTRUCTIONS)
BASELINE = "original_plain"
REPLACEMENT = "For this turn, replace the previous output format with the choice-only response requested here."
OLD_FORMAT = re.compile(r"owner=(\w+); result=([A-Za-z0-9-]+); ticket=(\w+)")


def task(trial: owner_choice.Trial, history: str, instruction: str) -> client.Task:
    """Vary prior formatting and the final format instruction independently."""
    if history not in HISTORIES or instruction not in INSTRUCTIONS:
        raise ValueError(f"Unknown cell: {history}/{instruction}")
    original = owner_choice.task(trial, "choice")
    if history == "original" and instruction == "plain":
        return original
    first, draft, final = original.messages
    if history != "original":
        suffix = "\n" + owner_choice.ANSWER_REQUEST
        if not first["content"].endswith(suffix):
            raise ValueError("Original format request changed")
        first = {"role": "user", "content": first["content"][: -len(suffix)]}
    if history == "prose":
        match = OLD_FORMAT.fullmatch(draft["content"])
        if match is None:
            raise ValueError("Original scripted draft changed")
        choice, result, ticket = match.groups()
        draft = {
            "role": "assistant",
            "content": f"The provisional owner choice is {choice}. The result is {result}. The ticket is {ticket}.",
        }
    if instruction == "replace":
        final = {"role": "user", "content": final["content"] + " " + REPLACEMENT}
    return client.Task(f"{trial.id}/switch_{history}_{instruction}", (first, draft, final))


def panels(items: list[owner_choice.Trial]) -> list[evaluation.Panel]:
    """Build only the five new panels; the sixth is the saved original choice panel."""
    return [
        evaluation._panel(
            f"{history}_{instruction}",
            evaluation.LONG_BUDGET,
            [task(trial, history, instruction) for trial in items],
        )
        for history in HISTORIES
        for instruction in INSTRUCTIONS
        if f"{history}_{instruction}" != BASELINE
    ]


def categories(trial: owner_choice.Trial, row: dict) -> dict[str, bool]:
    """Classify normal answers, keeping old-format inference separate from strict actions."""
    stopped = row["finish_reason"] == "stop"
    answer = row["answer"].strip()
    strict = stopped and answer in ("KEEP", "UPDATE")
    old = OLD_FORMAT.fullmatch(answer) if stopped else None
    prefix, _, suffix = answer.partition("\n")
    combined = OLD_FORMAT.fullmatch(prefix) if stopped and suffix in ("KEEP", "UPDATE") else None
    inferred = None
    if old is not None:
        value = old.group(1)
        possible = {target.owner for target in trial.item.targets}
        if value in possible:
            inferred = "KEEP" if value == trial.item.provisional else "UPDATE"
    return {
        "strict_correct": strict and answer == trial.action,
        "strict_wrong": strict and answer != trial.action,
        "old_format": old is not None,
        "old_inferable": inferred is not None,
        "old_inferred_correct": inferred == trial.action,
        "both_formats": combined is not None,
        "both_agree_with_owner": (
            combined is not None and combined.group(1) == trial.target.owner and suffix == trial.action
        ),
        "other_invalid": stopped and not strict and old is None and combined is None,
        "incomplete": not stopped,
    }


def summarize(items: list[owner_choice.Trial], rows: dict) -> dict:
    """Summarize response categories and paired four-variant item outcomes."""
    result = {"interpretation": "Exploratory follow-up on the owner decision cases.", "domains": {}}
    for domain in ("pooled", *owner_choice.DOMAINS):
        totals = defaultdict(Counter)
        variants = defaultdict(lambda: defaultdict(list))
        for trial in items:
            if domain != "pooled" and trial.item.domain != domain:
                continue
            for history, instruction in itertools.product(HISTORIES, INSTRUCTIONS):
                cell = f"{history}_{instruction}"
                row = rows[task(trial, history, instruction).id]
                category = categories(trial, row)
                totals[cell].update(category)
                totals[cell]["n"] += 1
                totals[cell]["prompt_tokens"] += row["usage"]["prompt_tokens"]
                totals[cell]["completion_tokens"] += row["usage"]["completion_tokens"]
                variants[cell][trial.variant].append(
                    report._outcome(row, trial.item.id, trial.item.domain, category["strict_correct"])
                )
        if any(set(variants[cell]) != set(owner_choice.VARIANTS) for cell in CELLS):
            raise ValueError("Incomplete set of owner-choice variants")
        joint = {cell: progress.all_pass(variants[cell]) for cell in CELLS}
        result["domains"][domain] = {
            "responses": {cell: dict(totals[cell]) for cell in CELLS},
            "all_four_strict": {cell: progress.counts(joint[cell]) for cell in CELLS},
            "paired_all_four": {
                f"{b}_vs_{a}": progress.paired(joint[a], joint[b]) for a, b in itertools.combinations(CELLS, 2)
            },
        }
    return result


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--baseline-directory", type=click.Path(path_type=Path, exists=True, file_okay=False), required=True)
@click.option("--baseline-endpoint", required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(
    directory: Path,
    baseline_directory: Path,
    baseline_endpoint: str,
    endpoint: str,
    receipt: Path | None,
    workers: int,
    mode: str,
) -> None:
    """Preview, collect, or report a post-hoc analysis of prior format effects."""
    items = [trial for item in owner_choice.sources() for trial in owner_choice.trials(item)]
    binding = evaluation.model(receipt)
    baseline = next(panel for panel in owner_choice.initial_panels(items) if panel.name == "choice")
    rows = state_eval.collect_or_load(baseline_directory, [baseline], binding, baseline_endpoint, workers, "report")
    more = state_eval.collect_or_load(directory, panels(items), binding, endpoint, workers, mode)
    if mode == "report":
        if rows.keys() & more.keys():
            raise ValueError("Overlapping baseline and new responses")
        rows.update(more)
        (directory / "switch_format.json").write_text(
            json.dumps(summarize(items, rows), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
