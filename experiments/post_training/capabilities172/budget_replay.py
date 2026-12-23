# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay a two-call assistant that passes only the selected budget to a fresh solver."""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import component_audit, packing, planning, progress, single_request
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report


def choose_plan(case: packing.Case, budget: dict, plans: dict) -> dict | None:
    """Pick a cached second request using only the two public amounts and the first reply."""
    if budget["finish_reason"] != "stop":
        return None
    value = budget["answer"].strip()
    if value == str(case.budget):
        return plans[f"{case.case_id}/direct"]
    if value == str(case.revised_budget):
        return plans[f"{case.case_id}/revised"]
    return None


def compose(trial: planning.Trial, budget: dict, plans: dict) -> progress.Outcome:
    """Charge each requested call and judge only the final answer against the active rule."""
    cost = report._outcome(budget, trial.case.case_id, trial.case.level, False)
    final = choose_plan(trial.case, budget, plans)
    if final is None:
        return replace(cost, finish="invalid_amount" if cost.finish == "stop" else cost.finish)
    value = final["answer"].strip()
    answer = report._outcome(final, cost.case_id, cost.stratum, value == trial.target, value == trial.foil)
    return replace(
        answer,
        prompt_tokens=cost.prompt_tokens + answer.prompt_tokens,
        response_tokens=cost.response_tokens + answer.response_tokens,
    )


def measure(single: dict, plans: dict) -> dict:
    """Compare the two-call strategy to one call on both rules and audit the conditional gap."""
    original = single_request.scores(single)
    clean, _ = planning.score_packing(plans)
    routed = defaultdict(list)
    sets = defaultdict(list)
    for case in packing.cases():
        for trial in single_request.trials(case):
            if not trial.variant.endswith("_plan"):
                continue
            rule = trial.variant.removesuffix("_plan")
            amount = single[f"{case.case_id}/{rule}_budget"]
            row = single[trial.task.id]
            routed[rule].append(compose(trial, amount, plans))
            _, label = component_audit.component_choices(trial, row["answer"], row["finish_reason"])
            sets[rule].append(report._outcome(row, case.case_id, case.level, label == "target", label == "alternative"))
    routed["both"] = progress.all_pass(routed)
    joint_sets = progress.all_pass(sets)
    both = original["both_plan"]
    eligible = {
        r.case_id
        for r in progress.all_pass({"amount": original["both_budget"], "clean": clean["solve_both"]})
        if r.correct
    }
    proposed = {r.case_id for r in sets["keep"] if r.distractor} & {r.case_id for r in sets["update"] if r.correct}
    return {
        "one_call": progress.counts(both),
        "two_calls": progress.counts(routed["both"]),
        "solve_both": progress.counts(clean["solve_both"]),
        "amounts": progress.counts(original["both_budget"]),
        "change": {k: progress.paired(original[f"{k}_plan"], rows) for k, rows in routed.items()},
        "ignoring_order_and_spacing": progress.counts(joint_sets),
        "both_amounts_and_both_clean_solutions": {
            "n": len(eligible),
            "one_call": sum(r.case_id in eligible and r.correct for r in both),
            "ignoring_order_and_spacing": sum(r.case_id in eligible and r.correct for r in joint_sets),
            "proposed_plan_under_both_rules": len(eligible & proposed),
        },
    }


@click.command()
@click.argument("single_dir", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.argument("planning_dir", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
def main(single_dir: Path, planning_dir: Path, endpoint: str, receipt: Path | None) -> None:
    """Replay two fully recorded panels with one model and the original response caps."""
    model = evaluation.model(receipt)
    tasks = [trial.task for case in packing.cases() for trial in single_request.trials(case)]
    panel = evaluation._panel("single", evaluation.LONG_BUDGET, tasks)
    clean, _ = planning.plan_panels()
    single = client.load_rows(single_dir / "single.jsonl", panel.tasks, model, panel.budget, endpoint)
    plans = client.load_rows(planning_dir / "packing.jsonl", clean.tasks, model, clean.budget, endpoint)
    if len(single) != len(panel.tasks) or len(plans) != len(clean.tasks):
        raise ValueError("Incomplete budget or planning panel")
    click.echo(json.dumps(measure(single, plans), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
