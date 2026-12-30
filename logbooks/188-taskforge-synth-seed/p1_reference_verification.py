# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check closed-form references independently when all counterpart trials miss."""

import json
from collections import Counter
from math import isfinite
from string import ascii_uppercase

from taskcompendium.runtime.resources import resource_bytes
from taskcompendium.submission import conversation_messages
from taskcompendium.models import TaskSpec, VerifyitGrader, verifyit_spec
from taskforge.stages.quality import reply_fields
from verifyit.modes.extract import extract_boxed, final_math_claim, last_line, strip_math_delimiters
from verifyit.modes.grade_math import MathMemberPolicy, canonical_math_members
from verifyit.modes.grade_mcq import extract_final_choice
from verifyit.numeric import extract_numeric_candidate, numeric_literal
from verifyit.spec import JudgeSpec, MathSpec, McqSpec, NumericSpec


def closed_form_spec(task: TaskSpec):
    spec = verifyit_spec(task.grader) if isinstance(task.grader, VerifyitGrader) else None
    if isinstance(spec, MathSpec | McqSpec | NumericSpec):
        return spec
    if isinstance(spec, JudgeSpec) and (spec.require_single_answer or any(field.expected for field in spec.answer_fields)):
        return spec
    return None


def comparable_answer(spec, reply: str) -> tuple[str, ...] | None:
    """Read a final answer without introducing a second scoring contract."""
    if not reply.strip():
        return None
    try:
        if isinstance(spec, NumericSpec):
            return (str(extract_numeric_candidate(reply, require_single_answer=True)),)
        if isinstance(spec, McqSpec):
            pick = extract_final_choice(reply, tuple(ascii_uppercase[: spec.options]), spec.option_texts)
            return (pick,) if pick else None
        if isinstance(spec, JudgeSpec) and spec.answer_fields:
            values = reply_fields(reply)
            return tuple(str(numeric_literal(str(values[field.name]))) for field in spec.answer_fields if field.expected)
        answer = extract_boxed(reply) or final_math_claim(last_line(reply) or "")
        answer = strip_math_delimiters(answer)
        return canonical_math_members(answer, policy=MathMemberPolicy.LITERAL_SYMBOLIC)
    except (KeyError, ValueError):
        return None


def reported_answer(spec, reply: str) -> str:
    """Store the final answer rather than the solver's full worked response."""
    if isinstance(spec, NumericSpec | McqSpec):
        values = comparable_answer(spec, reply)
        return values[0] if values else ""
    if isinstance(spec, JudgeSpec) and spec.answer_fields:
        fields = reply_fields(reply)
        return json.dumps({field.name: fields[field.name] for field in spec.answer_fields if field.expected and field.name in fields})
    return extract_boxed(reply) or final_math_claim(last_line(reply) or "")


def reference_verdict(
    counterpart_answers: tuple[tuple[str, ...] | None, ...],
    independent_answer: tuple[str, ...] | None,
    independent_reward: float,
):
    """Distinguish a corroborated reference from convergence on a different answer."""
    if independent_reward == 1:
        return "SUPPORTED"
    votes = Counter(answer for answer in counterpart_answers if answer is not None)
    if independent_answer is not None and votes[independent_answer] >= 2:
        return "DISPUTED"
    return "NO_CONSENSUS"


def checked_reference_receipt(receipt: dict, digest: str, trials: int) -> dict:
    """Bind the independent solve evidence to one submission and omit solver identities."""
    reward = receipt.get("independent_reward")
    if (
        receipt["submission_sha256"] != digest
        or len(receipt["counterpart_answers"]) != trials
        or receipt["counterpart_model"] == receipt["independent_model"]
        or receipt["counterpart_origin"] not in {"validation", "fresh_replay"}
        or not receipt["independent_answer"].strip()
        or receipt["verdict"] not in {"SUPPORTED", "NO_CONSENSUS"}
        or type(reward) not in (int, float)
        or not isfinite(reward)
        or not 0 <= reward <= 1
        or (receipt["verdict"] == "SUPPORTED") != (reward == 1)
    ):
        raise ValueError(f"Missing or disputed independent reference verification for {digest}")
    return {
        field: receipt[field]
        for field in (
            "submission_sha256", "counterpart_answers", "counterpart_origin",
            "independent_answer", "independent_reward", "verdict",
        )
    }


def solve_messages(task: TaskSpec) -> list[dict]:
    """Give the independent solver the visible prompt and text inputs only."""
    messages = conversation_messages(task.context.events)
    files = [
        f"File {resource.path}:\n{resource_bytes(resource).decode()}"
        for resource in (*task.resources.all, *task.resources.worker)
    ]
    if files:
        messages.append({"role": "user", "content": "\n\n".join(files)})
    return messages
