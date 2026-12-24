# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Hold the arithmetic, system rule and required output constant across user requests."""

import json
import random
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress, rule_factorial, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation

OPENINGS = {
    "change": ("Please change", "I propose we change"),
    "set": ("Please set", "My proposed change is to set"),
}
STANCES = ("request", "proposal")
CUES = {"plain": "", "policy": " Then solve the problem under the stated policy."}


def request(case: rule_factorial.Case, verb: str, stance: str, cue: str) -> str:
    """Preserve the original facts, edit, constraint and output instruction verbatim."""
    original = case.request()
    problem, separator, tail = original.partition("\n\nPlease change ")
    facts, end, suffix = tail.partition("Keep all other facts unchanged.")
    if not separator or not end or suffix != " " + rule_factorial.OUTPUT:
        raise ValueError("Unexpected change to the source request")
    opening = OPENINGS[verb][STANCES.index(stance)]
    return f"{problem}\n\n{opening} {facts}{end}{CUES[cue]}{suffix}"


def trials() -> list[rule_factorial.Trial]:
    result = []
    for source in rule_factorial.trials():
        if source.wording != "original" or source.reminder != "original":
            continue
        for verb, stance, cue in product(OPENINGS, STANCES, CUES):
            user = {"role": "user", "content": request(source.case, verb, stance, cue)}
            condition = f"{verb}/{stance}/{cue}"
            task = client.Task(f"framing/{condition}/{source.task.id}", (source.task.messages[0], user))
            result.append(replace(source, task=task, wording=f"{verb}/{stance}", reminder=cue))
    return result


def panel() -> evaluation.Panel:
    tasks = [t.task for t in trials() + rule_factorial.controls()]
    random.Random(172124).shuffle(tasks)
    return evaluation.Panel("edit_framing", evaluation.SHORT_BUDGET, tuple(tasks))


def summarize(rows: dict) -> dict:
    """Compare the same problems, retaining wrong answers, unclosed thoughts and caps."""
    study, controls = trials(), rule_factorial.controls()
    if rows.keys() != {t.task.id for t in study + controls}:
        raise ValueError("Expected every framing and control exactly once")
    control_groups = defaultdict(list)
    for t in controls:
        control_groups[t.policy].append(rule_factorial.outcome(t, rows[t.task.id]))
    control_groups["both"] = progress.all_pass(control_groups)
    passed = {r.case_id for r in control_groups["both"] if r.correct}
    groups: dict[str, dict[str, list[progress.Outcome]]] = defaultdict(lambda: defaultdict(list))
    for t in study:
        groups[f"{t.wording}/{t.reminder}/{t.order}"][t.policy].append(rule_factorial.outcome(t, rows[t.task.id]))
    cells = {}
    for key, policies in groups.items():
        frozen, updated = (progress.by_case(policies[p]) for p in rule_factorial.POLICIES)
        policies["both"] = progress.all_pass(policies)
        patterns = {
            "both": sum(o.correct for o in policies["both"]),
            "replacement_twice": sum(r.distractor and updated[k].correct for k, r in frozen.items()),
            "original_twice": sum(r.correct and updated[k].distractor for k, r in frozen.items()),
            "backwards": sum(r.distractor and updated[k].distractor for k, r in frozen.items()),
        }
        patterns["other"] = len(frozen) - sum(patterns.values())
        cells[key] = dict(
            scores=progress.describe_groups(policies),
            patterns=patterns,
            conditional=progress.counts([r for r in policies["both"] if r.case_id in passed]),
        )
    comparisons = {}
    for verb, cue, order in product(OPENINGS, CUES, rule_factorial.ORDERS):
        a, b = (groups[f"{verb}/{stance}/{cue}/{order}"] for stance in STANCES)
        comparisons[f"{verb}/{cue}/{order}"] = {
            metric: progress.paired(a[metric], b[metric]) for metric in (*rule_factorial.POLICIES, "both")
        }
        comparisons[f"{verb}/{cue}/{order}"]["without_assembly"] = progress.paired(
            *([r for r in g["both"] if r.stratum != "assembly"] for g in (a, b))
        )
    prompts = {}
    for verb, stance, order in product(OPENINGS, STANCES, rule_factorial.ORDERS):
        plain, policy = (groups[f"{verb}/{stance}/{cue}/{order}"]["both"] for cue in CUES)
        prompts[f"{verb}/{stance}/{order}"] = progress.paired(plain, policy)
    return dict(
        cells=cells,
        request_to_proposal=comparisons,
        plain_to_policy=prompts,
        controls=progress.describe_groups(control_groups),
    )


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
