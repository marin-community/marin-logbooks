# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare action and quantity handoffs while retaining the original proposal."""

import itertools
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import dispatch, dispatch_eval, progress, state_eval, state_tasks
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

HANDOFFS = ("action_handoff", "quantity_handoff")
METHODS = (*HANDOFFS, "control", "direct", "action_clean")


def task(branch: dispatch.Branch, label: str, amount: str | None = None) -> client.Task:
    """Render a fresh call with the original request and, when present, the public decision."""
    request = branch.request
    question = request.solve
    if label in HANDOFFS and (amount is None or amount not in request.clean):
        raise ValueError("Handoff requires a public selected quantity")
    if label == "action_handoff":
        assert amount is not None
        operation = dict(zip(request.clean, dispatch.OPERATIONS, strict=True))[amount]
        question += f"\nThe selected action is to {operation}."
    elif label == "quantity_handoff":
        question += f"\nThe selected final {request.field} is {amount}."
    elif label != "control":
        raise ValueError(f"Unknown handoff: {label}")
    return request.task(f"{branch.writer}/{label}", question)


def panels(examples: list[dispatch.Example], dispatch_rows: dict) -> list[evaluation.Panel]:
    """Derive contingent calls solely from the saved primary action responses."""
    selected = []
    for ex in examples:
        branch = ex.branch
        amount = branch.selected(dispatch.Method.ACTION, dispatch_rows[branch.task(dispatch.Method.ACTION).id])
        if amount is not None:
            selected.append((branch, amount))
    result = [evaluation._panel("control", state_tasks.SOLVE_BUDGET, [task(ex.branch, "control") for ex in examples])]
    if selected:
        result.extend(
            evaluation._panel(label, state_tasks.SOLVE_BUDGET, [task(b, label, amount) for b, amount in selected])
            for label in HANDOFFS
        )
    return result


def outcomes(ex: dispatch.Example, dispatch_rows: dict, rows: dict) -> dict[str, progress.Outcome]:
    branch, truth = ex.branch, ex.truth
    request = branch.request
    existing = dispatch_eval.outcomes(ex, dispatch_rows)
    decision = existing["action_decision"]
    amount = branch.selected(dispatch.Method.ACTION, dispatch_rows[branch.task(dispatch.Method.ACTION).id])
    result = {"direct": existing["direct"], "action_clean": existing["action"]}

    def score(row: dict) -> progress.Outcome:
        value = row["answer"].strip()
        return report._outcome(
            row, request.case_id, f"{request.domain}/{request.level}", value == truth.target, value == truth.foil
        )

    result["control"] = score(rows[task(branch, "control").id])
    for label in HANDOFFS:
        if amount is None:
            result[label] = replace(decision, finish="invalid" if decision.finish == "stop" else decision.finish)
        else:
            answer = score(rows[task(branch, label, amount).id])
            result[label] = replace(state_eval._compose(decision, answer), correct=decision.correct and answer.correct)
    return result


def summarize(examples: list[dispatch.Example], dispatch_rows: dict, rows: dict) -> dict:
    """Report each rule and the paired intersection, including every invalid decision."""
    domains = {}
    for domain in ("pooled", *sorted({ex.branch.request.domain for ex in examples})):
        groups = defaultdict(lambda: defaultdict(list))
        invalid = Counter()
        for ex in examples:
            branch = ex.branch
            if domain != "pooled" and branch.request.domain != domain:
                continue
            rule = branch.request.rule
            row = dispatch_rows[branch.task(dispatch.Method.ACTION).id]
            if branch.selected(dispatch.Method.ACTION, row) is None:
                invalid[rule] += 1
            for name, outcome in outcomes(ex, dispatch_rows, rows).items():
                groups[rule][name].append(outcome)
        for name in METHODS:
            groups["both"][name] = progress.all_pass({rule: groups[rule][name] for rule in state_tasks.RULES})
        domains[domain] = {
            "invalid_action": {rule: invalid[rule] for rule in state_tasks.RULES},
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
    """Compare handoffs using a fully validated saved dispatch run."""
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
    plan = panels(primary, dispatch_rows)
    if len(plan) == 1 and any((directory / f"{label}.jsonl").exists() for label in HANDOFFS):
        raise ValueError("Unexpected handoff rows for entirely invalid actions")
    rows = state_eval.collect_or_load(directory, plan, binding, endpoint, workers, mode)
    if mode == "report":
        (directory / "handoff.json").write_text(
            json.dumps(summarize(primary, dispatch_rows, rows), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
