# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage training-only length preferences for the Snowball stopping trials."""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from statistics import median

from finestore.rl.rollouts import GraderSource, GradeStatus, RolloutRecord, iter_rollouts
from finestore.rl.run_records import run_records_root
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec, TextMessage

from experiments.post_training.capabilities172 import compact_sft, materialize, release_meter, release_rl

PILOT_ATTEMPT = "a487809b623a"
BUDGET_SHA = "50d7dff85982ed75c21cbf5f5cfa346c82afc54343aaf973676a18b0599534a3"
BUDGET_LABEL = "ih172_median_generated"
SOLVED_LABEL = "ih172_shortest_clean"
MEDIAN_LABEL = "ih172_group_median_clean"
TAIL_LABEL = "ih172_longer_clean"
DRAWS = 4
GROUPS_PER_STEP = 128


def eligible_length(tokens: list[int], stop: str, grade: float | None) -> int | None:
    """Count the entire successful reply only when it has one complete leading reasoning span."""
    if grade != 1 or stop != "stop" or not tokens:
        return None
    if tokens[0] != release_meter.START_THINK or tokens.count(release_meter.START_THINK) != 1:
        return None
    usage = release_meter.count_output(tokens, stop)
    if usage.malformed or usage.unclosed or not usage.reasoning:
        return None
    return usage.generated


def training_medians(records: Iterable[RolloutRecord], tasks: list[TaskSpec]) -> dict[str, float]:
    """Reject incomplete or replayed training groups and isolate the training split before grading."""
    by_id = {task.id: task for task in tasks}
    lengths: dict[str, list[int]] = defaultdict(list)
    groups: dict[str, tuple[int, str]] = {}
    draws: dict[str, set[int]] = defaultdict(set)
    for row in records:
        attempt = row.attempt
        if attempt.phase != "train":
            continue
        key = attempt.task_id
        step = attempt.policy_step
        if attempt.attempt_id != PILOT_ATTEMPT or attempt.retry_index or step is None or key not in by_id:
            raise ValueError("Unexpected training attempt, step or task")
        group = (step, attempt.group_id)
        if groups.setdefault(key, group) != group or attempt.repetition_index in draws[key]:
            raise ValueError("Duplicate training group or draw")
        draws[key].add(attempt.repetition_index)
        (conversation,) = row.conversations
        prompt, reply = conversation.messages
        (expected,) = by_id[key].context.events
        if not isinstance(expected, TextMessage) or not prompt.message or prompt.generation:
            raise ValueError("Expected a single user prompt")
        if (prompt.message.role, prompt.message.content) != (expected.role, expected.content):
            raise ValueError("Training prompt mismatch")
        generation = reply.generation
        if generation is None or attempt.stop_reason != generation.stop_reason:
            raise ValueError("Invalid archived completion")
        (grade,) = attempt.grades
        if grade.source != GraderSource.TASK_GRADING or grade.status not in (
            GradeStatus.GRADED,
            GradeStatus.SUBMISSION_FAILURE,
        ):
            raise ValueError("Missing task verdict")
        if grade.status == GradeStatus.GRADED:
            length = eligible_length(generation.response_token_ids, generation.stop_reason, grade.score)
            if length is not None:
                lengths[key].append(length)
    if any(indices != set(range(DRAWS)) for indices in draws.values()):
        raise ValueError("Incomplete training group")
    if len(set(groups.values())) != len(groups) or Counter(step for step, _ in groups.values()) != {
        1: GROUPS_PER_STEP,
        2: GROUPS_PER_STEP,
    }:
        raise ValueError("Unexpected stopping pilot coverage")
    return {key: median(values) for key, values in lengths.items()}


def label_training(tasks: list[TaskSpec], budgets: dict[str, float]) -> list[TaskSpec]:
    """Attach budgets to training metadata without modifying the public prompt or task grader."""
    if not budgets.keys() <= {task.id for task in tasks}:
        raise ValueError("Budget outside the training split")
    result = []
    for task in tasks:
        if BUDGET_LABEL in task.labels:
            raise ValueError("Training task already has a length budget")
        if task.id in budgets:
            task = task.model_copy(update={"labels": {**task.labels, BUDGET_LABEL: str(budgets[task.id])}})
        result.append(task)
    return result


def stage(*, source: str, exports: str, output: str) -> None:
    """Build the constrained training panel and the original unlabelled greedy monitor."""
    train, monitor = release_rl.panels((StoragePath(source) / compact_sft.TRAIN_FILE).read_bytes())
    rows = iter_rollouts(run_records_root(exports), attempt_id=PILOT_ATTEMPT)
    budgets = training_medians(rows, train)
    payload = (json.dumps(budgets, sort_keys=True) + "\n").encode()
    if hashlib.sha256(payload).hexdigest() != BUDGET_SHA:
        raise ValueError("Stopping pilot medians differ from the frozen training budgets")
    materialize.write_panel(output, "train.parquet", label_training(train, budgets))
    materialize.write_panel(output, "validation.parquet", monitor)


def label_solved(task: TaskSpec, reference: str) -> TaskSpec:
    """Enable within-group comparison without adding a target length to the prompt."""
    if reference not in (SOLVED_LABEL, MEDIAN_LABEL, TAIL_LABEL):
        raise ValueError("Unknown solved group reference")
    if {SOLVED_LABEL, MEDIAN_LABEL, TAIL_LABEL, BUDGET_LABEL}.intersection(task.labels):
        raise ValueError("Training task already has a length rule")
    return task.model_copy(update={"labels": {**task.labels, reference: "1"}})


def stage_solved(*, source: str, output: str, reference: str) -> None:
    """Label training questions only, leaving the greedy monitor unchanged."""
    train, monitor = release_rl.panels((StoragePath(source) / compact_sft.TRAIN_FILE).read_bytes())
    materialize.write_panel(output, "train.parquet", [label_solved(task, reference) for task in train])
    materialize.write_panel(output, "validation.parquet", monitor)
