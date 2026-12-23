# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare one-call decision prompts against the saved dispatch baseline."""

import itertools
import json
from collections import defaultdict
from pathlib import Path

import click

from experiments.post_training.capabilities172 import dispatch, dispatch_eval, progress, state_eval, state_tasks
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

PROMPTS = {
    "primary": (
        "Before calculating, decide whether to leave the record as it stands or make the requested edit. "
        "Use that decision in the calculation. Return just the requested result."
    ),
    "control": (
        "Before calculating, read the details of the problem and decide how to organize the work. "
        "Check the calculation. Return just the requested result."
    ),
}
LABELS = (*PROMPTS, "explicit")
METHODS = ("primary", "control", "explicit_action", "explicit_result", "explicit_joint", "direct", "action_clean")


def task(branch: dispatch.Branch, label: str) -> client.Task:
    """Render a fixed request without using the hidden answer or the other rule."""
    request = branch.request
    if label in PROMPTS:
        question = f"{request.solve} {PROMPTS[label]}"
    elif label == "explicit":
        ask, instructions = request.solve.split(" Reply only with ", maxsplit=1)
        question = (
            f"{ask} First give KEEP to leave the record as it stands or UPDATE to make the requested edit, "
            f"then a vertical bar, then {instructions} Reply in the form KEEP|RESULT or UPDATE|RESULT without spaces."
        )
    else:
        raise ValueError(f"Unknown prompt: {label}")
    return request.task(f"{branch.writer}/{label}", question)


def panels(examples: list[dispatch.Example]) -> list[evaluation.Panel]:
    return [
        evaluation._panel(label, evaluation.LONG_BUDGET, [task(ex.branch, label) for ex in examples]) for label in LABELS
    ]


def outcomes(ex: dispatch.Example, dispatch_rows: dict, rows: dict) -> dict[str, progress.Outcome]:
    branch, truth = ex.branch, ex.truth
    request = branch.request
    stratum = f"{request.domain}/{request.level}"
    existing = dispatch_eval.outcomes(ex, dispatch_rows)
    result = {"direct": existing["direct"], "action_clean": existing["action"]}
    for label in PROMPTS:
        row = rows[task(branch, label).id]
        answer = row["answer"].strip()
        result[label] = report._outcome(row, request.case_id, stratum, answer == truth.target, answer == truth.foil)
    row = rows[task(branch, "explicit").id]
    action, separator, answer = row["answer"].strip().partition("|")
    action_ok = bool(separator) and action == request.rule.upper()
    action_wrong = bool(separator) and action in ("KEEP", "UPDATE") and not action_ok
    answer_ok = bool(separator) and answer == truth.target
    answer_wrong = bool(separator) and answer == truth.foil
    result["explicit_action"] = report._outcome(row, request.case_id, stratum, action_ok, action_wrong)
    result["explicit_result"] = report._outcome(row, request.case_id, stratum, answer_ok, answer_wrong)
    result["explicit_joint"] = report._outcome(
        row, request.case_id, stratum, action_ok and answer_ok, action_wrong or answer_wrong
    )
    return result


def summarize(examples: list[dispatch.Example], dispatch_rows: dict, rows: dict) -> dict:
    """Report rule-level and paired-rule scores, with matched comparisons and token costs."""
    domains = {}
    for domain in ("pooled", *sorted({ex.branch.request.domain for ex in examples})):
        groups = defaultdict(lambda: defaultdict(list))
        for ex in examples:
            if domain != "pooled" and ex.branch.request.domain != domain:
                continue
            for name, outcome in outcomes(ex, dispatch_rows, rows).items():
                groups[ex.branch.request.rule][name].append(outcome)
        for name in METHODS:
            groups["both"][name] = progress.all_pass({rule: groups[rule][name] for rule in state_tasks.RULES})
        domains[domain] = {
            "counts": {rule: {name: progress.counts(group[name]) for name in METHODS} for rule, group in groups.items()},
            "paired": {
                rule: {f"{b}_vs_{a}": progress.paired(group[a], group[b]) for a, b in itertools.combinations(METHODS, 2)}
                for rule, group in groups.items()
            },
        }
    return {"domains": domains}


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--dispatch-directory", type=click.Path(path_type=Path, exists=True, file_okay=False), required=True)
@click.option("--dispatch-endpoint", required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(min=1), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(
    directory: Path,
    dispatch_directory: Path,
    dispatch_endpoint: str,
    endpoint: str,
    receipt: Path | None,
    workers: int,
    mode: str,
) -> None:
    """Compare one-call prompts with a fully validated saved dispatch run."""
    examples = dispatch.study()
    binding = evaluation.model(receipt)
    dispatch_rows = state_eval.collect_or_load(
        dispatch_directory,
        dispatch.panels([ex.branch for ex in examples]),
        binding,
        dispatch_endpoint,
        workers,
        "report",
    )
    primary = [ex for ex in examples if ex.branch.writer == "primary"]
    rows = state_eval.collect_or_load(directory, panels(primary), binding, endpoint, workers, mode)
    if mode == "report":
        (directory / "one_call.json").write_text(
            json.dumps(summarize(primary, dispatch_rows, rows), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
