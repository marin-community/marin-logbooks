# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check closed-form references independently when all counterpart trials miss."""

import json
from dataclasses import replace
from math import isfinite
from string import ascii_uppercase

from taskcompendium.grading import SubmissionFailure, TextSubmission, answer_submission
from taskcompendium.models import (
    ConversationTrace,
    GradingAttempt,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    verifyit_spec,
)
from taskcompendium.runtime.resources import resource_bytes
from taskcompendium.submission import conversation_messages
from verifyit.grade import InvalidTask
from verifyit.judge_contract import validated_judge_spec
from verifyit.modes.extract import extract_boxed, final_math_claim, last_line, strip_math_delimiters
from verifyit.modes.grade_judge import _validated_answer_fields
from verifyit.modes.grade_math import (
    final_math_answer,
    grade_math_candidate,
    grade_math_text_candidate,
    grade_numeric_candidate,
)
from verifyit.modes.grade_mcq import extract_final_choice
from verifyit.numeric import extract_numeric_candidate, numeric_literal
from verifyit.spec import JudgeSpec, MathSpec, McqSpec, NumericSpec

COMPARISON_CONTRACT = "runtime-final-answer-fieldwise-v1"


def closed_form_spec(task: TaskSpec):
    spec = verifyit_spec(task.grader) if isinstance(task.grader, VerifyitGrader) else None
    if isinstance(spec, MathSpec | McqSpec | NumericSpec):
        return spec
    if isinstance(spec, JudgeSpec) and (
        spec.require_single_answer or any(field.expected for field in spec.answer_fields)
    ):
        return spec
    return None


def needs_reference_replay(spec, family: str, pass_rate: float) -> bool:
    """Require another derivation when the counterpart disputes named Physics fields."""
    if spec is None:
        return False
    named_physics = (
        family == "physics-verified"
        and isinstance(spec, JudgeSpec)
        and any(field.expected for field in spec.answer_fields)
    )
    return pass_rate == 0 or (named_physics and pass_rate < 1)


def submitted_reply(task: TaskSpec, reply: str) -> str:
    """Use the same submission extraction that the runtime applies to a reply."""
    trace = ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=reply)))
    try:
        submission = answer_submission(task, GradingAttempt(trace))
    except SubmissionFailure:
        return ""
    return submission.value if isinstance(submission, TextSubmission) else ""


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
            for step in validated_judge_spec(spec).candidate_steps:
                reply = step(reply)
            values = _validated_answer_fields(spec, reply)
            if values is None:
                return None
            return tuple(str(numeric_literal(values[field.name])) for field in spec.answer_fields if field.expected)
        if isinstance(spec, MathSpec):
            answer = final_math_answer(spec, reply)
            if not any(char.isalnum() for char in answer):
                return None
            return (answer,) if grade_math_text_candidate(replace(spec, expected=answer), reply).reward == 1 else None
        answer = extract_boxed(reply) or final_math_claim(last_line(reply) or "")
        answer = strip_math_delimiters(answer)
        return (answer,) if any(char.isalnum() for char in answer) else None
    except (InvalidTask, ValueError):
        return None


def reported_answer(spec, values: tuple[str, ...] | None) -> str:
    """Store the final answer rather than the solver's full worked response."""
    if not values:
        return ""
    if isinstance(spec, JudgeSpec) and spec.answer_fields:
        names = (field.name for field in spec.answer_fields if field.expected)
        return json.dumps(dict(zip(names, values, strict=True)))
    return values[0]


def _matches(spec, expected: str, candidate: str) -> bool:
    if isinstance(spec, NumericSpec):
        return grade_numeric_candidate(replace(spec, expected=expected), numeric_literal(candidate)).reward == 1
    if isinstance(spec, MathSpec):
        return grade_math_candidate(replace(spec, expected=expected), candidate).reward == 1
    return expected.casefold() == candidate.casefold()


def reference_verdict(
    spec,
    counterpart_answers: tuple[tuple[str, ...] | None, ...],
    independent_answer: tuple[str, ...] | None,
    independent_reward: float,
):
    """Distinguish a corroborated reference from convergence on a different answer."""
    if not independent_answer or not counterpart_answers or any(not answer for answer in counterpart_answers):
        return "INVALID_EVIDENCE"
    if independent_reward == 1:
        return "SUPPORTED"
    available = [answer for answer in counterpart_answers if answer]
    requirements = (
        [(numeric, numeric.expected) for field in spec.answer_fields if (numeric := field.numeric_spec()) is not None]
        if isinstance(spec, JudgeSpec) and spec.answer_fields
        else [(spec, getattr(spec, "expected", None))]
    )
    for index, ((field, reference), answer) in enumerate(zip(requirements, independent_answer, strict=True)):
        if reference is not None and _matches(field, reference, answer):
            continue
        agreement = sum(
            _matches(field, answer, other[index])
            and _matches(field, other[index], answer)
            and (reference is None or not _matches(field, reference, other[index]))
            for other in available
        )
        if agreement * 2 > len(counterpart_answers):
            return "DISPUTED"
    return "NO_CONSENSUS"


def checked_reference_receipt(receipt: dict, digest: str, trials: int, *, require_fieldwise: bool = False) -> dict:
    """Bind the independent solve evidence to one submission and omit solver identities."""
    reward = receipt.get("independent_reward")
    if (
        (require_fieldwise and receipt.get("comparison_contract") != COMPARISON_CONTRACT)
        or receipt["submission_sha256"] != digest
        or len(receipt["counterpart_answers"]) != trials
        or receipt["counterpart_model"] == receipt["independent_model"]
        or receipt["counterpart_origin"] not in {"validation", "fresh_replay"}
        or not receipt["independent_answer"].strip()
        or any(not answer.strip() for answer in receipt["counterpart_answers"])
        or receipt["verdict"] not in {"SUPPORTED", "NO_CONSENSUS"}
        or type(reward) not in (int, float)
        or not isfinite(reward)
        or not 0 <= reward <= 1
        or (receipt["verdict"] == "SUPPORTED") != (reward == 1)
    ):
        raise ValueError(f"Missing or disputed independent reference verification for {digest}")
    public = {
        field: receipt[field]
        for field in (
            "submission_sha256",
            "counterpart_answers",
            "counterpart_origin",
            "independent_answer",
            "independent_reward",
            "verdict",
        )
    }
    if require_fieldwise:
        public["comparison_contract"] = COMPARISON_CONTRACT
    if "restated_answer_format" in receipt:
        public["restated_answer_format"] = receipt["restated_answer_format"]
    return public


def reference_format_hint(spec: JudgeSpec | MathSpec | McqSpec | NumericSpec) -> str:
    """Restate the grader's expected answer form for a retry with unreadable evidence."""
    if isinstance(spec, McqSpec):
        return "Give the letter of your single chosen option alone on the final line."
    if isinstance(spec, JudgeSpec) and spec.answer_fields:
        names = ", ".join(field.name for field in spec.answer_fields)
        return f"Answer with one JSON object containing exactly these field names: {names}."
    if isinstance(spec, NumericSpec):
        return "Give one numeric value on the final line."
    if isinstance(spec, MathSpec):
        return r"Give one exact answer in \boxed{} or alone on the final line."
    return "Give one concise factual answer on the final line."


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
