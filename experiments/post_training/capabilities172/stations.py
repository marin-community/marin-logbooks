# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Isolate the use of station capacity on development schedules with and without supplied job orders."""

import asyncio
import itertools
import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from string import ascii_uppercase

import click

from experiments.post_training.capabilities172 import (
    applied,
    applied_eval,
    progress,
    schedule_controls,
    scheduling,
    transfer_report,
)
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation

_PARALLEL = "Each station can run one job at a time. Stations can run in parallel."
_UNLIMITED = (
    "There is no limit to how many jobs can run at once, including on the same station. "
    "Its downtime still applies to every job there."
)
_ORDER = (
    "Give a single priority list of the jobs to minimize the overall finish time. "
    "Every predecessor must appear before its successors. A scheduler visits your list in order. "
    "It appends each job to its assigned station as early as the rules allow, after any jobs already "
    "placed on that station. It can start jobs on different stations in parallel. "
    "Return just the job letters in priority order, each once, with no spaces or punctuation."
)
_BOTH = (
    "First calculate the largest total number of processing hours assigned to any one station, "
    "excluding idle time and downtime. Then find the earliest finish time for all jobs under the rules above. "
    "This cannot be less than the first number. Return just these two integers in that order separated by a space."
)
_PLAN = (
    "Give a schedule attaining the earliest possible finish. Return just the integer start times of all jobs "
    "in alphabetical job order, followed by the time all jobs are finished. Separate the numbers by spaces."
)
_WORK = "work_finish"
_SCHEDULE = "start_times"
_ORDER_ONLY = "priority"
_RELAXED = "unlimited"
_LIST = "station_order"
_EDGES = "predecessors"


@dataclass(frozen=True)
class Plan:
    order: str
    starts: tuple[int, ...]
    finish: int


def place(jobs: list[scheduling.Job], windows: list[scheduling.Window], order: str) -> Plan | None:
    """Place jobs in priority order without fixing illegal output or optimizing the submitted choices."""
    if "".join(sorted(order)) != ascii_uppercase[: len(jobs)]:
        return None
    free = [0] * len(windows)
    starts = [0] * len(jobs)
    ends = [0] * len(jobs)
    for label in order:
        i = ord(label) - ord("A")
        job = jobs[i]
        if any(ends[j] == 0 for j in job.predecessors):
            return None
        t = max(free[job.station], max((ends[j] for j in job.predecessors), default=0))
        left, right = windows[job.station]
        starts[i] = right if t < right and t + job.duration > left else t
        ends[i] = free[job.station] = starts[i] + job.duration
    return Plan(order, tuple(starts), max(ends))


def _optimal_order(jobs: list[scheduling.Job], windows: list[scheduling.Window], optimum: int) -> str:
    for labels in itertools.permutations(ascii_uppercase[: len(jobs)]):
        plan = place(jobs, windows, "".join(labels))
        if plan is not None and plan.finish == optimum:
            return plan.order
    raise ValueError("No schedule found at the reference optimum")


def probes(cases: list[applied.Case]) -> dict[str, list[applied.Case]]:
    """Two oracle prompts express identical station orders as lists or as additional precedence edges."""
    panels: dict[str, list[applied.Case]] = {k: [] for k in (_RELAXED, _LIST, _EDGES, _WORK, _SCHEDULE, _ORDER_ONLY)}
    for c in cases:
        jobs, windows = schedule_controls._parse(c.question)
        q = schedule_controls._QUESTION
        if not c.question.endswith(q) or c.question.count(_PARALLEL) != 1:
            raise ValueError("Unexpected schedule wording")
        order = _optimal_order(jobs, windows, c.answer)
        extra = jobs.copy()
        lines = []
        for i in range(len(windows)):
            station = [ord(s) - ord("A") for s in order if jobs[ord(s) - ord("A")].station == i]
            lines.append(
                f"Station {i+1} must process jobs in this order: " + ", ".join(ascii_uppercase[j] for j in station) + "."
            )
            for prev, j in itertools.pairwise(station):
                parents = tuple(sorted(set(jobs[j].predecessors) | {prev}))
                extra[j] = replace(jobs[j], predecessors=parents)
        prompt = scheduling._render(tuple(extra), tuple(windows))
        if schedule_controls.limits(prompt).critical != c.answer:
            raise ValueError("Added dependencies do not encode the reference schedule")
        stem = c.question.removesuffix(q)
        panels[_RELAXED].append(
            replace(
                c,
                question=c.question.replace(_PARALLEL, _UNLIMITED),
                answer=schedule_controls.limits(c.question).critical,
            )
        )
        panels[_LIST].append(replace(c, question=stem + "\n".join([*lines, q])))
        panels[_EDGES].append(replace(c, question=prompt))
        for name, instruction in ((_WORK, _BOTH), (_SCHEDULE, _PLAN), (_ORDER_ONLY, _ORDER)):
            panels[name].append(replace(c, question=stem + instruction))
    return panels


def defects(
    jobs: list[scheduling.Job], windows: list[scheduling.Window], starts: tuple[int, ...], finish: int
) -> set[str]:
    """Check a proposed timetable independently of the order generator, allowing idle time."""
    ends = [t + job.duration for t, job in zip(starts, jobs, strict=True)]
    problems = set()
    if max(ends) != finish:
        problems.add("wrong_maximum")
    for i, job in enumerate(jobs):
        t = starts[i]
        left, right = windows[job.station]
        if t < 0:
            problems.add("negative_start")
        if t < right and left < ends[i]:
            problems.add("downtime")
        if any(t < ends[j] for j in job.predecessors):
            problems.add("dependency")
        if any(jobs[j].station == job.station and t < ends[j] and starts[j] < ends[i] for j in range(i)):
            problems.add("overlap")
    return problems


def score(panel: str, cases: list[applied.Case], rows: dict) -> tuple[list[progress.Outcome], Counter]:
    """Count a priority list only if replay is optimal, and a timetable only if it is a valid witness."""
    if panel in (_RELAXED, _LIST, _EDGES):
        return applied_eval.scores(cases, rows)
    if {c.case_id for c in cases} != rows.keys():
        raise ValueError("The station probe is incomplete")
    if panel not in (_WORK, _SCHEDULE, _ORDER_ONLY):
        raise ValueError(panel)
    counts = Counter()
    results = []
    for c in cases:
        jobs, windows = schedule_controls._parse(c.question)
        row = rows[c.case_id]
        answer = row["answer"].strip()
        correct = False
        if row["finish_reason"] != "stop" or row["flags"]["unclosed_think"]:
            counts["unfinished"] += 1
        elif panel == _ORDER_ONLY:
            plan = place(jobs, windows, answer)
            if plan is None:
                counts["illegal_order"] += 1
            else:
                counts["valid"] += 1
                correct = plan.finish == c.answer
        elif not re.fullmatch(r"(?:0|[1-9][0-9]{0,8})(?: (?:0|[1-9][0-9]{0,8}))+", answer) or len(answer.split()) != (
            2 if panel == _WORK else len(jobs) + 1
        ):
            counts["format"] += 1
        else:
            *values, finish = map(int, answer.split())
            counts["finish_correct"] += finish == c.answer
            if panel == _WORK:
                work = schedule_controls.limits(c.question).work
                counts["work_correct"] += values[0] == work
                counts["self_contradiction"] += finish < values[0]
                counts["below_work"] += finish < work
                correct = finish == c.answer and values[0] == work
            else:
                problems = defects(jobs, windows, tuple(values), finish)
                counts.update(problems)
                counts["valid"] += not problems
                correct = finish == c.answer and not problems
        counts["correct"] += correct
        results.append(transfer_report._outcome(row, c.case_id, f"{c.family}/{c.level}", correct))
    return results, counts


def plan_for(name: str, cases: list[applied.Case]) -> evaluation.Panel:
    if name in (_RELAXED, _LIST, _EDGES):
        return replace(applied_eval.panels(cases)[1], name=name)
    tasks = [client.Task(c.case_id, ({"role": "user", "content": c.question},)) for c in cases]
    return evaluation._panel(name, evaluation.LONG_BUDGET, tasks)


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(exists=True, path_type=Path))
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
@click.option("--suite", type=click.Choice(("order", "construct", "both")), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str, suite: str, workers: int) -> None:
    """Use the original development questions for all changes to the rules and required output."""
    groups = probes(scheduling.cases("dev"))
    binding = evaluation.model(receipt)
    plan = []
    results = {}
    for name, cases in groups.items():
        group = "order" if name in (_RELAXED, _LIST, _EDGES) else "construct"
        if suite not in ("both", group):
            continue
        panel = plan_for(name, cases)
        plan.append(panel)
        click.echo(f"{name} {len(panel.tasks)} {client._panel_identity(panel.tasks, binding, panel.budget, endpoint)}")
        rows = client.load_rows(directory / f"{name}.jsonl", panel.tasks, binding, panel.budget, endpoint)
        if mode == "report":
            outcomes, checks = score(name, cases, rows)
            results[name] = {"grades": dict(checks), "overall": progress.counts(outcomes)}
    if mode == "collect":
        asyncio.run(evaluation.run(plan, binding, endpoint, directory, workers))
    if mode == "report":
        (directory / "stations.json").write_text(json.dumps(results, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
