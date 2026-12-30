# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure final service outcomes from the private fresh desk replay."""

import argparse
import json
from collections import Counter
from pathlib import Path

from rolloutengine.harness.office.desk import DeskSession, DeskSetup
from rolloutengine.harness.office.desk_api import Store
from taskcompendium.models import TaskSpec, TextMessage

from experiments.post_training.festival.browser import FRESH_DIGEST, desk_catalog

SERVICES = {
    "Zendesk": {"tickets", "comments", "users"},
    "Stripe": {"invoices", "charges", "customers", "refunds", "credit_notes", "balance_transactions"},
    "Google Calendar": {"calendars", "calendar_names"},
}


def outcomes(task: TaskSpec, case: dict) -> tuple[set[str], set[str]]:
    """Find services with mismatches or no changes using the original canonicalization."""
    setup = DeskSetup.model_validate(task.environment_requirements.tool_providers["festival"].initial_state)
    session = DeskSession(setup)
    assert session.state.model_dump() == case["before"]
    before = session.snapshot().value
    session.state = Store.model_validate(case["after"])
    after = session.snapshot().value
    expected = task.grader.parameters["expected"]
    assert isinstance(after, dict) and isinstance(before, dict) and isinstance(expected, dict)
    assert before.keys() == after.keys() == expected.keys() == set.union(*SERVICES.values())

    def changed(left: dict, right: dict) -> set[str]:
        return {app for app, keys in SERVICES.items() if any(left[k] != right[k] for k in keys)}

    required = set(task.labels["apps"].split(","))
    assert changed(before, expected) == required
    return changed(after, expected), required - changed(before, after)


def summarize(archive: Path, report: Path, replay: Path):
    """Count whole-task successes, incomplete services and rejected calls."""
    tasks = desk_catalog(archive, FRESH_DIGEST)
    raw = json.loads(report.read_text())
    assert raw["archive"] == FRESH_DIGEST
    cases = {}
    for path in replay.glob("*.json"):
        case = json.loads(path.read_text())
        cases[case["requirement"]] = case
    assert len(cases) == len(tasks)
    counts: Counter[tuple[str, str]] = Counter()
    errors = Counter()
    for task, row in zip(tasks.values(), raw["rows"], strict=True):
        assert task.id == row["id"]
        apps = task.labels["apps"]
        event = task.context.events[0]
        assert isinstance(event, TextMessage)
        missed, unchanged = outcomes(task, cases[event.content])
        assert row["reward"] == int(not missed)
        counts[apps, "total"] += 1
        counts[apps, "pass"] += int(not missed)
        counts["outcome", ", ".join(sorted(missed)) or "passed"] += 1
        for app in apps.split(","):
            counts[app, "required"] += 1
            counts[app, "correct"] += int(app not in missed)
            counts[app, "untouched"] += int(app in unchanged)
        counts["stop", row["stop"]] += 1
        turns = row["turns"]
        counts["total", "completion tokens"] += sum(turn["usage"]["completion_tokens"] for turn in turns)
        counts["total", "no calls"] += int(not row["observations"])
        counts["total", "dispatched"] += len(row["observations"])
        rejected = [msg["error"] for obs in row["observations"] if "error" in (msg := json.loads(obs["content"]))]
        errors.update(rejected)
        counts["attempts with rejections", "pass" if row["reward"] else "fail"] += int(bool(rejected))
    for k, v in counts.items():
        print(k, v)
    print("Rejected calls", errors.total(), errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    summarize(args.archive, args.report, args.replay)
