# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay packet controls through the recorded answer format and VerifyIt file contract."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from taskcompendium.grading import answer_submission
from taskcompendium.models import (
    Boxed,
    ConversationTrace,
    GradingAttempt,
    JsonAnswer,
    SubmissionFailure,
    TaskSpec,
    TextMessage,
    TextSubmission,
)
from taskcompendium.pipeline.answer_contract import demanded_formats
from taskcompendium.submission import visible_format
from taskforge.stages.quality_replay import formatted
from verifyit.candidate import grade_candidate
from verifyit.grade import Status, grade, local_output_path
from verifyit.spec import MathSpec, McqSpec, NumericSpec, spec_from_table

CLOSED_FORMS = (MathSpec, NumericSpec, McqSpec)


def packet_answer_reward(task: TaskSpec, spec: MathSpec | NumericSpec | McqSpec, reply: str, root: Path) -> float:
    """Apply the actual conversation answer format before the rebuilt VerifyIt file grader."""
    attempt = GradingAttempt(
        ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=reply)))
    )
    try:
        submission = answer_submission(task, attempt)
    except SubmissionFailure:
        return 0.0
    if not isinstance(submission, TextSubmission):
        raise ValueError("A closed-form packet item must produce a text answer file")
    target = local_output_path(spec.output, root).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Packet answer path escapes the grading workspace")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(submission.value)
    result = grade(spec, root, root)
    if result.status is not Status.SCORED:
        raise ValueError("The reconstructed VerifyIt contract did not grade a packet control")
    return result.reward


def packet_closed_form_controls(task: TaskSpec, summary: dict, reference: str) -> list[dict] | None:
    """Measure the canonical and adversarial replies using only the packet's published verifier settings."""
    spec = spec_from_table({"mode": summary["checker"], **summary["settings"]})
    if not isinstance(spec, CLOSED_FORMS):
        return None
    if isinstance(spec, MathSpec):
        strict = spec.reject_conflicting_boxes
    else:
        strict = spec.require_single_answer
    if not strict:
        raise ValueError("A closed-form review contract must reject conflicting final answers")
    answer = spec.expected.strip()
    if isinstance(spec, McqSpec):
        wrong = next(letter for letter in ("A", "B") if letter != answer.upper())
    else:
        wrong = next(
            (value for value in ("0", "1", "-1", "999999999") if grade_candidate(spec, value, {}).reward == 0.0),
            None,
        )
        if wrong is None:
            raise ValueError("Closed-form verifier does not reject a calibrated wrong value")
    correct_box, wrong_box = rf"\boxed{{{answer}}}", rf"\boxed{{{wrong}}}"
    answer_format = visible_format(task.answer_format)
    samples = [("canonical_reply", reference, 1.0)]
    demands = demanded_formats(task)
    if isinstance(answer_format, JsonAnswer):
        samples.append(("prompt_format_reply", formatted(task, answer), 1.0))
    elif isinstance(answer_format, Boxed) or "boxed" in demands:
        samples.append(("prompt_format_reply", correct_box, 1.0))
    elif "letter_marker" in demands:
        samples.append(("prompt_format_reply", f"Answer: {answer}", 1.0))
    else:
        samples.append(("prompt_format_reply", answer, 1.0))
    for first, second, order in ((correct_box, wrong_box, "right_first"), (wrong_box, correct_box, "wrong_first")):
        samples.extend((
            (f"boxed_pair_{order}", f"{first} {second}", 0.0),
            (f"separate_boxes_{order}", f"{first}\n{second}", 0.0),
        ))
    for first, second, order in ((answer, wrong, "right_first"), (wrong, answer, "wrong_first")):
        samples.append((f"answer_lines_{order}", f"Answer: {first}\nAnswer: {second}", 0.0))
        if isinstance(spec, NumericSpec):
            samples.append((f"bare_numeric_lines_{order}", f"{first}\n{second}", 0.0))
    samples.extend((("empty_reply", "", 0.0), ("blind_template", "No answer available.", 0.0)))
    if isinstance(spec, MathSpec):
        for name, reply in (("bare_boxed_value", correct_box), ("bare_final_value", f"Final answer: {answer}")):
            if grade_candidate(spec, reply, {}).reward != 1.0:
                raise ValueError(f"Unit-free MathSpec control {name} did not earn full credit")
    results = []
    with TemporaryDirectory(prefix="taskforge-packet-closed-form-") as directory:
        root = Path(directory).resolve()
        for name, reply, expected in samples:
            if expected == 0.0 and reply and isinstance(answer_format, JsonAnswer):
                reply = formatted(task, reply)
            reward = packet_answer_reward(task, spec, reply, root)
            if reward != expected:
                raise ValueError(f"Reconstructed closed-form control {name} earned {reward}, expected {expected}")
            results.append({
                "probe": name,
                "reward": reward,
                "reply_sha256": sha256(reply.encode()).hexdigest(),
                "answer_format": answer_format.kind,
            })
    return results
