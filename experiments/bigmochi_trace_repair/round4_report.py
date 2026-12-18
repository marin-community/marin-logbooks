# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconcile Round 4 results and emit aggregate metrics and per-row failure receipts."""

import argparse
import json
import re
from collections import Counter
from itertools import pairwise
from typing import Any

from rigging.filesystem.s3_compat import configure_coreweave_s3
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import resource_bytes

from experiments.bigmochi_trace_repair import common, round4_inputs, run, stats


def minutes(value: Any) -> int | None:
    match = re.fullmatch(r"(\d{1,2})(?::(\d\d))?\s*(am|pm)?", str(value).strip(), re.IGNORECASE)
    if match is None:
        return None
    hours, fractional, meridiem = match.groups()
    hour = int(hours)
    if meridiem:
        hour = hour % 12 + (12 if meridiem.lower() == "pm" else 0)
    return hour * 60 + int(fractional or 0)


def constraint_failed(constraint: Any, start: int, end: int) -> bool:
    if not isinstance(constraint, str):
        return False
    match = re.fullmatch(r"(after|before|at)\s+(.+)", constraint, re.IGNORECASE)
    if match:
        relation, time = match.groups()
        boundary = minutes(time)
        if boundary is not None:
            return {"after": start < boundary, "before": end > boundary, "at": start != boundary}[relation.lower()]
    match = re.fullmatch(r"between\s+(.+)\s+and\s+(.+)", constraint, re.IGNORECASE)
    if match:
        first, last = map(minutes, match.groups())
        if first is not None and last is not None:
            return start < first or end > last
    return False


def calendar_findings(row: dict[str, Any]) -> list[str]:
    """Compare a rejected schedule to the verifier's explicit event fields without emitting those values."""
    try:
        schedule = json.loads((row.get("tail") or {}).get("text", ""))
    except json.JSONDecodeError:
        return ["answer is not valid JSON"]
    if not isinstance(schedule, list) or not all(isinstance(event, dict) for event in schedule):
        return ["answer is not an event list"]
    spec = TaskSpec.model_validate(common.task_spec_blob(row["task_id"]))
    resource = next((item for item in spec.resources.verifier if item.path.endswith("verifier_data.json")), None)
    if resource is None:
        return []
    expected = json.loads(resource_bytes(resource)).get("expected_events")
    if not isinstance(expected, dict):
        return []
    actual = {str(event.get("event_id")): event for event in schedule}
    problems = []
    if len(actual) != len(schedule):
        problems.append("duplicate event identifiers")
    if expected.keys() - actual.keys():
        problems.append(f"{len(expected.keys() - actual.keys())} required event identifiers omitted")
    if actual.keys() - expected.keys():
        problems.append(f"{len(actual.keys() - expected.keys())} extra event identifiers")
    for field in ("event_name", "duration"):
        mismatches = sum(
            field in expected[key]
            and isinstance(expected[key][field], (str, int))
            and actual[key].get(field) != expected[key][field]
            for key in actual.keys() & expected.keys()
        )
        if mismatches:
            problems.append(f"{mismatches} event {field.replace('_', ' ')} mismatches")
    intervals = []
    outside_window = 0
    missed_time_constraints = 0
    for event in schedule:
        start = minutes(event.get("start_time"))
        duration = event.get("duration")
        if start is None or not isinstance(duration, int):
            continue
        end = start + duration
        intervals.append((start, end))
        contract = expected.get(str(event.get("event_id")), {})
        earliest, latest = minutes(contract.get("min_time")), minutes(contract.get("max_time"))
        outside_window += (earliest is not None and start < earliest) or (latest is not None and end > latest)
        missed_time_constraints += constraint_failed(contract.get("constraint"), start, end)
    intervals.sort()
    if any(end > next_start for (_, end), (next_start, _) in pairwise(intervals)):
        problems.append("overlapping events")
    if outside_window:
        problems.append(f"{outside_window} events outside their recorded time windows")
    if missed_time_constraints:
        problems.append(f"{missed_time_constraints} explicit time constraint violations")
    return problems


def failure(row: dict[str, Any]) -> dict[str, Any]:
    """Report the terminal cause without printing model answers or private verifier output."""
    grade = row.get("grade") or {}
    stage = row.get("stage") or grade.get("status") or row["status"]
    detail = row.get("detail") or ""
    if stage == "validate" and "leak of the repair" in detail:
        tail = row.get("tail") or {}
        generated = "\n".join((row.get("rewrite") or "", tail.get("reasoning") or "", tail.get("text") or ""))
        terms = sorted({term.lower() for term in run.REPAIR_LEAK.findall(generated)})
        if terms:
            detail += " (" + ", ".join(terms) + ")"
    if stage == "machine":
        if "first tool turn did not complete" in detail:
            detail = "the first tool turn did not complete its reasoning"
        elif "without closing reasoning" in detail:
            detail = (
                "continuation ended without closing reasoning "
                + detail.partition("without closing reasoning")[2].strip()
            )
        else:
            detail = detail.partition(":")[0]
    if grade.get("reward") is not None and row.get("stage") is None:
        detail = f"task grader returned {grade['reward']} credit"
        if row["family"] == "if_calendar":
            issues = calendar_findings(row)
            if issues:
                detail += " (" + ", ".join(issues) + ")"
    if not detail:
        reason = grade.get("reason") or ""
        detail = f"grader status {grade.get('status', 'missing')}"
        if reason:
            detail += f" ({reason.partition(':')[0][:70]})"
    detail = re.sub(r"(?i)\b(?:https?://|s3://)\S+", "[URI]", detail)
    replay = row.get("replay") or {}
    return {
        "id": row["rollout_id"],
        "task": row["task_id"],
        "stage": stage,
        "cause": detail[:240],
        "reward": grade.get("reward"),
        "retry_count": row.get("retries_used"),
        "replay_mismatches": replay.get("mismatch_count"),
        "replay_fields": sorted({issue["field"] for issue in replay.get("mismatches", [])}),
        "trial_outcomes": [
            {"try": t["try"], "stage": t["stage"], "reward": t["reward"], "finish_reason": t["finish_reason"]}
            for t in row.get("trials", [])
        ],
    }


def report(version: str, family: str, selection: set[str]) -> None:
    rows = stats.rows(version, family)
    if len(rows) != len(selection) or {row["rollout_id"] for row in rows} != selection:
        raise ValueError(f"{version}/{family} does not account for every expected rollout")
    assembled = list(common.jsonl_gz(f"{common.OUTPUT}/assembled/{version}/{family}.jsonl.gz"))
    joined = {row["rollout_id"] for row in assembled if row["assembly"] == "joined"}
    correct = {row["rollout_id"] for row in rows if (row.get("grade") or {}).get("reward") == 1.0}
    if not joined <= correct:
        raise ValueError(f"{version}/{family} includes a joined row below full credit")
    tries = Counter()
    first_correct = Counter()
    generated = []
    length_rows = []
    stages = Counter()
    terminal_length = 0
    for row in rows:
        trials = row.get("trials", [])
        for trial in trials:
            tries[trial["try"]] += 1
            if trial.get("generated_tokens") is not None:
                generated.append(trial["generated_tokens"])
        if row["rollout_id"] in joined and trials:
            first_correct[len(trials)] += 1
        if row["rollout_id"] not in joined:
            receipt = failure(row)
            stages[receipt["stage"]] += 1
            tail = row.get("tail") or {}
            detail = row.get("detail") or ""
            if tail.get("finish_reason") == "length" or "finish=length" in detail or "token limit" in detail:
                terminal_length += 1
            if version == "round4-fresh" and family in {"if_calendar", "taskforge"}:
                print("ROUND4_FAILURE", family, json.dumps(receipt), flush=True)
        if version == "round4-long":
            tail = row.get("tail") or {}
            length_rows.append(
                {
                    "id": row["rollout_id"][:12],
                    "closed": tail.get("closed"),
                    "finish": tail.get("finish_reason"),
                    "tokens": tail.get("generated_tokens"),
                    "reasoning_tokens": tail.get("reasoning_tokens"),
                    "correct": row["rollout_id"] in correct,
                    "joined": row["rollout_id"] in joined,
                    "elapsed": tail.get("elapsed"),
                }
            )
    print(
        "ROUND4_RESULT",
        json.dumps(
            {
                "version": version,
                "family": family,
                "n": len(rows),
                "unique_tasks": len({row["task_id"] for row in rows}),
                "correct": len(correct),
                "joined": len(joined),
                "tries": tries,
                "first_join_by_try": first_correct,
                "generated_tokens": sum(generated),
                "row_elapsed_seconds": sum(row.get("elapsed") or 0.0 for row in rows),
                "failure_stages": stages,
                "terminal_length": terminal_length,
                "length_rows": length_rows,
                "assembly_failures": Counter(row.get("reason") for row in assembled if row["assembly"] != "joined"),
            }
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=("all", "long", "fresh"), default="all", nargs="?")
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.cohort in {"all", "long"}:
        for family in ("polaris", "reasoning_gym"):
            report("round4-long", family, {row["rollout_id"] for row in round4_inputs.length_stops(family)})
    if args.cohort in {"all", "fresh"}:
        for family, ids in json.loads(round4_inputs.SELECTION.read_text()).items():
            report("round4-fresh", family, set(ids))


if __name__ == "__main__":
    main()
