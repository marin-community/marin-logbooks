# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Confirm numeric optima and independently requested schedule witnesses."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import applied, applied_eval, progress, scheduling, state_eval, stations
from experiments.post_training.capabilities172 import transfer_eval as evaluation

PANELS = ("time", "start_times", "priority")


def build(cases: list[applied.Case]) -> tuple[dict[str, list[applied.Case]], list[evaluation.Panel]]:
    """Build the established requests, with disjoint IDs for the merged collector."""
    if not cases or any(not c.case_id for c in cases) or len({c.case_id for c in cases}) != len(cases):
        raise ValueError("Source IDs must be nonempty and unique")
    probes = stations.probes(cases)
    groups = {"time": cases, "start_times": probes["start_times"], "priority": probes["priority"]}
    originals = [applied_eval.panels(cases)[1]] + [stations.plan_for(k, groups[k]) for k in PANELS[1:]]
    panels = [
        replace(panel, name=name, tasks=tuple(replace(t, id=f"{name}/{t.id}") for t in panel.tasks))
        for name, panel in zip(PANELS, originals, strict=True)
    ]
    return groups, panels


def outcomes(
    groups: dict[str, list[applied.Case]], rows: dict
) -> tuple[dict[str, list[progress.Outcome]], dict[str, Counter]]:
    """Score each source once and sum token costs across joint outcomes."""
    if set(groups) != set(PANELS):
        raise ValueError("Missing panel")
    source = groups["time"]
    ids = {c.case_id for c in source}
    if not source or len(ids) != len(source):
        raise ValueError("Duplicate or empty sources")
    for group in groups.values():
        if len(group) != len(ids) or {c.case_id for c in group} != ids:
            raise ValueError("Mismatched source IDs")
    expected = {f"{panel}/{key}" for panel in PANELS for key in ids}
    if rows.keys() != expected or any(row["id"] != key for key, row in rows.items()):
        raise ValueError("Incomplete or mismatched responses")
    measured = {}
    checks = {}
    for panel in PANELS:
        panel_rows = {key: rows[f"{panel}/{key}"] for key in ids}
        if panel == "time":
            measured[panel], checks[panel] = applied_eval.scores(source, panel_rows)
        else:
            measured[panel], checks[panel] = stations.score(panel, groups[panel], panel_rows)
    start = progress.by_case(measured["start_times"])
    priority = progress.by_case(measured["priority"])
    witnesses = progress.all_pass({"start_times": measured["start_times"], "priority": measured["priority"]})
    either = [replace(o, correct=start[o.case_id].correct or priority[o.case_id].correct) for o in witnesses]
    for name, parts in {
        "time_and_start_times": {"time": measured["time"], "start_times": measured["start_times"]},
        "time_and_priority": {"time": measured["time"], "priority": measured["priority"]},
        "time_and_either": {"time": measured["time"], "either": either},
        "time_and_both": {
            "time": measured["time"],
            "start_times": measured["start_times"],
            "priority": measured["priority"],
        },
    }.items():
        measured[name] = progress.all_pass(parts)

    return measured, checks


def _summary(items: list[progress.Outcome]) -> dict:
    counts = progress.counts(items)
    counts["failure"] = counts["n"] - counts["correct"]
    return counts


def describe(groups: dict[str, list[applied.Case]], rows: dict) -> dict:
    """Keep panel and family diagnostics alongside the primary comparison."""
    measured, checks = outcomes(groups, rows)
    return {
        "overall": {name: _summary(items) for name, items in measured.items()},
        "by_stratum": {
            stratum: {name: _summary([o for o in items if o.stratum == stratum]) for name, items in measured.items()}
            for stratum in sorted({o.stratum for o in measured["time"]})
        },
        "checks": {name: dict(counts) for name, counts in checks.items()},
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
def main(directory: Path, mode: str, endpoint: str, receipt: Path | None, workers: int) -> None:
    """Evaluate the untouched heldout scheduling sources."""
    groups, plan = build(scheduling.cases("heldout"))
    rows = state_eval.collect_or_load(directory, plan, evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / "schedule_witness.json").write_text(json.dumps(describe(groups, rows), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
