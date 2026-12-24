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

from experiments.post_training.capabilities172 import progress, replication, rule_factorial, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.hierarchy163.edit_report import _interval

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


def decisions(rows: dict) -> dict[str, dict[str, list[progress.Outcome]]]:
    """Compare the same problems, retaining wrong answers, unclosed thoughts and caps."""
    study, controls = trials(), rule_factorial.controls()
    if rows.keys() != {t.task.id for t in study + controls}:
        raise ValueError("Expected every framing and control exactly once")
    groups: dict[str, dict[str, list[progress.Outcome]]] = defaultdict(lambda: defaultdict(list))
    control_groups = groups["controls"]
    for t in controls:
        control_groups[t.policy].append(rule_factorial.outcome(t, rows[t.task.id]))
    for t in study:
        groups[f"{t.wording}/{t.reminder}/{t.order}"][t.policy].append(rule_factorial.outcome(t, rows[t.task.id]))
    for policies in groups.values():
        policies["both"] = progress.all_pass(policies)
    return groups


def compare(before: dict, after: dict) -> dict:
    """Compare models on paired decisions and the change in benefit from the reminder."""
    left, right = decisions(before), decisions(after)
    contrasts = {}
    for key, previous in left.items():
        current = right[key]
        change = progress.paired(previous["both"], current["both"])
        if key != "controls":
            frozen, updated = (progress.by_case(current[p]) for p in rule_factorial.POLICIES)
            change["lost_to_replacement_twice"] = sum(
                r.correct and frozen[r.case_id].distractor and updated[r.case_id].correct for r in previous["both"]
            )
        contrasts[key] = change
    changes = {}
    for verb, stance, order in product(OPENINGS, STANCES, rule_factorial.ORDERS):
        a, b, c, d = (
            progress.by_case(model[f"{verb}/{stance}/{cue}/{order}"]["both"]) for model in (left, right) for cue in CUES
        )
        paired = [(a[k].stratum, d[k].correct - c[k].correct - b[k].correct + a[k].correct) for k in sorted(a)]
        changes[f"{verb}/{stance}/{order}"] = dict(
            gain=sum(z for _, z in paired) / len(paired), interval_95=_interval(paired)
        )
    keys = sorted(k for k in left if k != "controls")
    overall = replication.contrast([left[k]["both"] for k in keys], [right[k]["both"] for k in keys])
    return dict(cells=contrasts, change_in_reminder_effect=changes, mean=overall)


def summarize(rows: dict) -> dict:
    groups = decisions(rows)
    control_groups = groups.pop("controls")
    passed = {r.case_id for r in control_groups["both"] if r.correct}
    cells = {}
    for key, policies in groups.items():
        frozen, updated = (progress.by_case(policies[p]) for p in rule_factorial.POLICIES)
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
@click.option(
    "--reference",
    type=(str, str, click.Path(path_type=Path, exists=True, file_okay=False)),
    metavar="ENDPOINT RECEIPT DIRECTORY",
)
def main(
    directory: Path,
    endpoint: str,
    receipt: Path | None,
    mode: str,
    workers: int,
    reference: tuple[str, str, Path] | None,
) -> None:
    if reference and mode != "report":
        raise click.UsageError("Reference comparison requires report mode")
    plan = panel()
    rows = state_eval.collect_or_load(directory, [plan], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        if reference:
            tag, path, folder = reference
            binding = evaluation.model(None if path == "release" else Path(path))
            before = state_eval.collect_or_load(folder, [plan], binding, tag, workers, "report")
            click.echo(json.dumps(compare(before, rows), sort_keys=True, allow_nan=False))
            return
        (directory / f"{plan.name}.json").write_text(json.dumps(summarize(rows), sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
