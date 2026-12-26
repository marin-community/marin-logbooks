# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check converted keys against the visible prompt and a plausible wrong submission."""

import argparse
import json
from collections import Counter
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

import pyarrow.parquet as pq
from native import recover
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.pipeline.controls import answer_reply, run_controls
from taskcompendium.pipeline.models import Controls, Reply

QUESTION = (
    "Each pair gives the model dimension and macro loss. Consider only dimensions 512, 1536 and 2432. "
    "Find the minimum eligible loss, rounded to six decimal places (ties to even). Return one number. "
)


def candidate_answers(task: TaskSpec) -> tuple[str, str]:
    """Re-solve from the converted question. The parser only supports this one template."""
    (event,) = task.context.events
    assert isinstance(event, TextMessage) and event.role == "user" and event.content.startswith(QUESTION)
    pairs = json.loads(event.content.removeprefix(QUESTION), parse_float=Decimal)
    filtered = min(value for dim, value in pairs if dim in (512, 1536, 2432))
    naive = min(value for dim, value in pairs)
    unit = Decimal("1e-6")
    return str(filtered.quantize(unit, rounding=ROUND_HALF_EVEN)), str(naive.quantize(unit, rounding=ROUND_HALF_EVEN))


def positive(task: TaskSpec) -> Reply:
    """Give the answer implied by the eligible pairs in the question."""
    return answer_reply(task, candidate_answers(task)[0])


def negative(task: TaskSpec) -> Reply:
    """Use the unfiltered shortcut only where its value is demonstrably different."""
    right, wrong = candidate_answers(task)
    assert right != wrong
    return answer_reply(task, wrong)


def audit(path: Path) -> dict:
    """Group check outcomes by design label only after computing submissions."""
    outcomes = {}
    for row in pq.read_table(path).to_pylist():
        task = recover(row, "diagnostic")
        eligible, naive = candidate_answers(task)
        calls = [Controls(golden=positive)]
        if eligible != naive:
            calls.append(Controls(negative=negative))
        checks = [run_controls(task, controls=control, machines=None).checks[0] for control in calls]
        bucket = outcomes.setdefault("planted" if row["path"].startswith("bad-key-") else "clean", Counter())
        for check in checks:
            bucket[f"{check.check}/{check.status}"] += 1
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    print(json.dumps(audit(parser.parse_args().parquet), sort_keys=True, indent=2))
