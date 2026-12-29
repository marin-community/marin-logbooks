# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a training-only mix of attendance practice and complete Festival tasks."""

import argparse
import asyncio
import hashlib
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from random import Random

import pyarrow as pa
import pyarrow.parquet as pq
from rolloutengine.harness.festival.runtime import INTERFACE, FestivalProvider
from rolloutengine.models import ModelRequest, ModelTurn, TraceMode
from taskcompendium.grading_result import Outcome
from taskcompendium.models import TaskSpec

from .corpus import Split, Workflow, engine, rollout, state_task, workflows
from .language import generations
from .validate import Control, Policy, check

PRACTICE_CONTROLS = (Control.REFERENCE, Control.NOOP, Control.PARTIAL, Control.WRONG_GROUP, Control.OVERREACH)
PER_ACTION = 48
FULL_TASKS = 144


def attendance_task(workflow: Workflow, language: Mapping[str, str]) -> TaskSpec:
    """Keep only the attendance instruction, tools and records from a training workflow."""
    if workflow.split != Split.TRAIN:
        raise ValueError("Practice can only use training fixtures")
    initial = workflow.initial()
    target = workflow.expected(initial)
    initial.services.clear()
    target.services.clear()
    return state_task(
        f"attendance.{workflow.identity}",
        " ".join([language["scope"], language[workflow.update.action]]),
        INTERFACE,
        FestivalProvider(),
        initial.model_dump(mode="json"),
        target.model_dump(mode="json"),
        {"split": Split.TRAIN.value, "source_app": workflow.update.app},
    )


class AttendancePolicy:
    """Run the inspection and attendance portion of the full reference."""

    def __init__(self, workflow: Workflow, control: Control):
        self.policy = Policy(workflow, control)

    async def __call__(self, request: ModelRequest) -> ModelTurn:
        if self.policy.steps == 2:
            self.policy.control = Control.NOOP
        turn = await self.policy(request)
        if self.policy.steps == 2 and self.policy.control == Control.PARTIAL:
            return replace(turn, message={**turn.message, "tool_calls": turn.message["tool_calls"][:1]})
        return turn


async def build(language: Mapping[str, str], output: Path) -> None:
    """Check the exact training mix through the rollout engine before releasing it."""
    population = [w for w in workflows() if w.split == Split.TRAIN]
    Random(17).shuffle(population)
    rows = []
    counts = Counter[str]()
    runtime = engine()
    for index, workflow in enumerate(population):
        if index < FULL_TASKS:
            task = workflow.task(language)
            await check(runtime, workflow, TaskSpec.model_validate_json(task.model_dump_json()))
        else:
            action = workflow.update.action
            if counts[action] >= PER_ACTION:
                continue
            task = attendance_task(workflow, language)
            counts[action] += 1
            spec = rollout(TaskSpec.model_validate_json(task.model_dump_json()), TraceMode.MESSAGES)
            for control in PRACTICE_CONTROLS:
                result = await runtime.run_task(spec, AttendancePolicy(workflow, control))
                if result.grade.status != Outcome.GRADED or result.grade.reward != float(control == Control.REFERENCE):
                    raise ValueError((task.id, control, result.grade))
        rows.append(task.model_dump_json())
    if set(counts) != {w.update.action for w in population} or set(counts.values()) != {PER_ACTION}:
        raise ValueError(counts)
    table = pa.table({"task_spec": rows})
    with output.open("xb") as stream:
        pq.write_table(table, stream, compression="zstd")
    if not pq.read_table(output).equals(table):
        raise ValueError("Practice release changed in storage")
    print(counts, len(rows), hashlib.sha256(output.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    asyncio.run(build({row.key: row.text for row in generations(args.language)}, args.output))


if __name__ == "__main__":
    main()
