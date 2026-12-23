# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate reading a schedule, executing a rule, finding the optimum and running out of time."""

import asyncio
import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import click

from experiments.post_training.capabilities172 import applied, applied_eval, progress, scheduling
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation

_RULE = (
    "Begin with empty schedules. At each step consider every unscheduled job whose predecessors have all "
    "been scheduled. For each, find its earliest legal start when appended after all jobs already assigned "
    "to its station. Take the job with the earliest such start and schedule it at that time. Break ties "
    "by longer duration, then by earlier letter. Repeat until all jobs are scheduled."
)
_QUESTION = "What is the earliest time by which all jobs can be finished?"
_LOAD = (
    "For this question count only hours of processing, excluding downtime, waiting and idle time. "
    "Add up the durations assigned to each station separately. What is the largest of those sums?"
)
_GUIDE = (
    "Check your answer against two limits. The busiest station must have time to run all its jobs. "
    "A feasible schedule gives an upper limit. To construct one, use the following rule. "
    + _RULE
    + " This is only a starting point. Look for a shorter valid schedule before you answer."
)
_EXTENDED = client.Budget(7168, 1024, 8192)


@dataclass(frozen=True)
class Limits:
    work: int
    station: int
    critical: int
    greedy: int

    @property
    def lower(self) -> int:
        return max(self.station, self.critical)


def _parse(question: str) -> tuple[list[scheduling.Job], list[scheduling.Window]]:
    windows = [(int(a), int(b)) for a, b in re.findall(r"downtime from time (\d+) to time (\d+)", question)]
    rows = re.findall(r"Job ([A-G]) takes (\d+) h on station (\d+)\. Predecessors are ([A-G, ]+|none)\.", question)
    if not windows or len(rows) != question.count("Job ") or [r[0] for r in rows] != list("ABCDEFG"[: len(rows)]):
        raise ValueError("Could not reconstruct schedule")
    jobs = [
        scheduling.Job(int(n), int(station) - 1, tuple(ord(c) - ord("A") for c in parents.split(", ") if c != "none"))
        for _, n, station, parents in rows
    ]
    return jobs, windows


def _station_finish(durations: list[int], window: scheduling.Window) -> int:
    """Relax dependencies and fit the largest possible subset before downtime."""
    start, end = window
    total = sum(durations)
    if total <= start:
        return total
    fits = {0}
    for duration in durations:
        fits |= {x + duration for x in fits if x + duration <= start}
    return end + total - max(fits)


def limits(question: str) -> Limits:
    """Compute lower bounds and a feasible list schedule from the rendered question."""
    jobs, windows = _parse(question)
    work = [[j.duration for j in jobs if j.station == i] for i in range(len(windows))]
    station = max(_station_finish(ds, w) for ds, w in zip(work, windows, strict=True))

    def start(job: scheduling.Job, earliest: int) -> int:
        left, right = windows[job.station]
        return right if earliest < right and earliest + job.duration > left else earliest

    @cache
    def critical(i: int) -> int:
        job = jobs[i]
        ready = max((critical(p) for p in job.predecessors), default=0)
        return start(job, ready) + job.duration

    free = [0] * len(windows)
    finishes: dict[int, int] = {}
    while len(finishes) < len(jobs):
        options = []
        for i, job in enumerate(jobs):
            if i in finishes or any(p not in finishes for p in job.predecessors):
                continue
            first = max((finishes[p] for p in job.predecessors), default=0)
            t = start(job, max(free[job.station], first))
            options.append((t, -job.duration, i))
        chosen, _, index = min(options)
        selected = jobs[index]
        finishes[index] = free[selected.station] = chosen + selected.duration
    return Limits(max(map(sum, work)), station, max(critical(i) for i in range(len(jobs))), max(free))


def controls(cases: list[applied.Case]) -> dict[str, list[applied.Case]]:
    """Keep the job list, resource constraints and output contract fixed across probes."""
    result: dict[str, list[applied.Case]] = {name: [] for name in ("load", "execute", "guide", "given_load")}
    for c in cases:
        b = limits(c.question)
        if not b.work <= b.lower <= c.answer <= b.greedy or not c.question.endswith(_QUESTION):
            raise ValueError(f"Invalid reference for {c.case_id}")
        stem = c.question.removesuffix(_QUESTION)
        execute = _RULE + " At what time does the last job in that schedule finish?"
        result["load"].append(replace(c, question=stem + _LOAD, answer=b.work))
        result["execute"].append(replace(c, question=stem + execute, answer=b.greedy))
        result["guide"].append(replace(c, question=f"{stem}{_GUIDE}\n{_QUESTION}"))
        fact = f"The busiest station has {b.work} hours of assigned work, before allowing for any downtime or waiting."
        result["given_load"].append(replace(c, question=f"{stem}{fact}\n{_QUESTION}"))
    return result


def audit(cases: list[applied.Case], rows: dict) -> dict:
    """Partition every model answer by how it relates to the feasible time interval."""
    outcomes, grades = applied_eval.scores(cases, rows)
    errors = Counter()
    for c, score in zip(cases, outcomes, strict=True):
        b = limits(c.question)
        row = rows[c.case_id]
        answer = row["answer"].strip()
        if score.correct:
            errors["exact"] += 1
        elif score.finish != "stop" or row["flags"]["unclosed_think"] or not re.fullmatch(r"-?(0|[1-9][0-9]*)", answer):
            errors["unfinished_or_format"] += 1
        elif int(answer) < b.work:
            errors["below_work"] += 1
        elif int(answer) < b.lower:
            errors["below_bound"] += 1
        elif int(answer) < c.answer:
            errors["below_optimum"] += 1
        elif int(answer) <= b.greedy:
            errors["above_optimum"] += 1
        else:
            errors["above_greedy"] += 1
    return {"errors": dict(errors), "grades": dict(grades), "overall": progress.counts(outcomes)}


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(exists=True, path_type=Path))
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
@click.option("--suite", type=click.Choice(("extended", "controls", "both")), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str, suite: str, workers: int) -> None:
    """Run development interventions with a fixed model and hashed requests."""
    cases = scheduling.cases("dev")
    variants = {}
    if suite in ("extended", "both"):
        variants["extended"] = cases
    if suite in ("controls", "both"):
        variants.update(controls(cases))
    plan = []
    binding = evaluation.model(receipt)
    results = {}
    for name, panel_cases in variants.items():
        panel = replace(applied_eval.panels(panel_cases)[1], name=name)
        if name == "extended":
            panel = replace(panel, budget=_EXTENDED)
        plan.append(panel)
        click.echo(f"{name} {len(panel.tasks)} {client._panel_identity(panel.tasks, binding, panel.budget, endpoint)}")
        rows = client.load_rows(directory / f"{name}.jsonl", panel.tasks, binding, panel.budget, endpoint)
        if mode == "report":
            if name in ("load", "execute"):
                outcomes, grades = applied_eval.scores(panel_cases, rows)
                results[name] = {"grades": dict(grades), "overall": progress.counts(outcomes)}
            else:
                results[name] = audit(panel_cases, rows)
    if mode == "collect":
        asyncio.run(evaluation.run(plan, binding, endpoint, directory, workers))
    if mode == "report":
        (directory / "controls.json").write_text(json.dumps(results, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
