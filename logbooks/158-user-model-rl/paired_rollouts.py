# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched, message-only rollouts on the pilot tasks with in-process graders."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.harness.user_proxy import UserProxyProvider
from rolloutengine.models import Model, RolloutLimits, TaskRolloutSpec, TraceMode
from shellbox.context import ShellboxContext
from taskcompendium.grading_result import Outcome
from taskcompendium.models import TaskSpec
from taskcompendium.user_proxy import ASK_USER_TOOL, USER_PROXY_ACTION_INTERFACE

LIMITS = RolloutLimits(
    max_turns=6,
    max_total_tokens=None,
    model_turn_timeout=180,
    tool_turn_timeout=90,
    total_turn_timeout=None,
    attempt_timeout=600,
    verifier_timeout=30,
    cleanup_timeout=5,
)


@dataclass(frozen=True)
class FidelityExample:
    """One interactive task paired with its private audit record."""

    full_spec: TaskSpec
    interactive_spec: TaskSpec
    audit: dict[str, Any]


@dataclass(frozen=True)
class Attempt:
    passed: bool
    questions: int
    messages: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class PairedResult:
    task_id: str
    full: Attempt
    no_ask: Attempt
    with_ask: Attempt


async def grade_attempt(engine: RolloutEngine, task: TaskSpec, agent: Model) -> Attempt:
    spec = TaskRolloutSpec(
        task=task, harness="shell", task_machine=None, verifier_machine=None, limits=LIMITS, trace=TraceMode.MESSAGES
    )
    result = await engine.run_task(spec, agent)
    grade = result.grade
    if grade.status not in (Outcome.GRADED, Outcome.SUBMISSION_FAILURE):
        raise RuntimeError(f"{task.id} had no usable grade ({grade.status}): {grade.error}")
    messages = tuple(result.rollout.conversations[-1].messages)
    questions = sum(
        call["function"]["name"] == ASK_USER_TOOL.name for message in messages for call in message.get("tool_calls", ())
    )
    return Attempt(grade.status == Outcome.GRADED and grade.reward == 1.0, questions, messages)


async def run_paired_rollouts(
    examples: Sequence[FidelityExample], agent: Model, provider: UserProxyProvider, *, concurrency: int
) -> list[PairedResult]:
    """Grade the same tasks with full instructions, vague instructions, and access to the user."""
    harness = ShellHarness(command_timeout=None, tools={USER_PROXY_ACTION_INTERFACE: provider})
    engine = RolloutEngine(ShellboxContext(), {"shell": harness})
    sem = asyncio.Semaphore(concurrency)

    async def run_one(ex: FidelityExample) -> PairedResult:
        full, interactive = ex.full_spec, ex.interactive_spec
        if full.grader != interactive.grader or full.resources != interactive.resources:
            raise ValueError(f"Unmatched graders for {full.id}")
        # Reuse the full control's tool-free environment with just the visible prompt changed.
        vague = full.model_copy(update={"id": ex.audit["task_id"] + ":no_ask", "context": interactive.context})
        async with sem:
            return PairedResult(
                ex.audit["task_id"],
                await grade_attempt(engine, full, agent),
                await grade_attempt(engine, vague, agent),
                await grade_attempt(engine, interactive, agent),
            )

    return list(await asyncio.gather(*(run_one(ex) for ex in examples)))
