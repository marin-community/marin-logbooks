# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build evidence-based regression probes for the P1 family graders."""

import re
from dataclasses import asdict, dataclass
from functools import cache
from hashlib import sha256
from inspect import getsource
from math import isfinite

from p1_quality import quality_profile
from taskcompendium.grading_result import Outcome
from taskcompendium.models import TaskSpec, TextMessage, VerifyitGrader, verifyit_spec
from taskforge.model.controls import Candidate, ControlKind
from taskforge.model.quality import QualityProfile
from taskforge.model.workpiece import Workpiece
from taskforge.resources.grading import WorkspaceControl
from taskforge.stages.quality import canonical_reply, read_choices
from taskforge.stages.quality_contract import proof_grader_issues as check_proof_grader
from taskforge.stages.quality_replay import (
    BINARY_NEGATIVE_PROBES,
    COMPLETE_PROOF,
    DISAVOWAL_PREFIX,
    DRY_ANSWER,
    ENDORSEMENT_PROBES,
    FIELD_NEGATION_PROBE,
    JUDGE_HEDGE,
    JUDGE_NEGATION,
    NONZERO_TOLERANCE,
    REFERENCE_SENTENCE,
    RESEARCH_PROMPT_ONLY,
    ROUNDED_NUMERIC_FIELDS,
    GraderProbe,
    ProbeExpectation,
    contract_probes,
    formatted,
    judge_claim_reply,
)
from verifyit.modes import grade_judge
from verifyit.spec import JudgeSpec, McqExtraction, McqSpec

MULTIPLE_CHOICE = frozenset({"genomeqa", "gpqa-diamond", "longbench-v2", "supergpqa-2500"})
NUMERIC = frozenset({"genomeqa", "pdbthink", "physics-verified", "frontierscience-olympiad", "imo-answerbench"})
PROOF = frozenset({"imo-proofbench"})
NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?!\w)")
KEY = re.compile(r"(?i)\s*(?:ANSWER:\s*)?([A-J])\s*")
PACKET_JUDGE_MODEL = "zai-org/GLM-5.3-Flash"
PACKET_JUDGE_URL = "https://api.together.ai/v1"
PACKET_JUDGE_EFFORT = "high"


@cache
def judge_implementation_sha256() -> str:
    return sha256(getsource(grade_judge).encode()).hexdigest()


def packet_judge_pin() -> dict[str, str]:
    return {
        "model": PACKET_JUDGE_MODEL,
        "base_url": PACKET_JUDGE_URL,
        "reasoning_effort": PACKET_JUDGE_EFFORT,
        "verifyit_judge_sha256": judge_implementation_sha256(),
    }


@dataclass(frozen=True)
class Probe:
    name: str
    reply: str
    coincides_with_key: bool = False
    expectation: ProbeExpectation = ProbeExpectation.ZERO


def numeric_option(option):
    match = NUMBER.search(option)
    return float(match.group()) if match else float("inf")


def grader_probes(task: TaskSpec, family: str, evidence: dict, oracle: str | None) -> tuple[Probe, ...]:
    """Build applicable zero-credit cases from a task's visible contract and private seed."""
    prompt = "\n".join(event.content for event in task.context.events if isinstance(event, TextMessage))
    tests = [Probe("blind_template", evidence.get("blind_template") or "I completed the requested work.")]
    if document := evidence.get("document"):
        tests.append(Probe("verbatim_source", document))
    if family in NUMERIC:
        numbers = list(dict.fromkeys(NUMBER.findall(oracle or "") or NUMBER.findall(prompt)))[:16]
        if numbers:
            spray = ", ".join((*numbers, "-131.625", "0.000372", "731.25", "999"))
            tests.append(Probe("number_spray", f"Possible values include {spray}."))
    if family == "mrcr" and (wrong := evidence.get("wrong_needle")):
        tests.append(Probe("wrong_needle", wrong))
    if family in MULTIPLE_CHOICE:
        choices = read_choices(task)
        if choices is not None and choices.valid:
            options = dict(choices.entries)
            spec = verifyit_spec(task.grader) if isinstance(task.grader, VerifyitGrader) else None
            matched = KEY.fullmatch(oracle) if oracle else None
            correct = (
                spec.expected.strip().upper() if isinstance(spec, McqSpec) else matched[1].upper() if matched else None
            )
            style = (
                "ANSWER: {}"
                if "ANSWER:" in prompt
                or (
                    isinstance(spec, McqSpec)
                    and isinstance(task.grader, VerifyitGrader)
                    and task.grader.placement is not None
                    and spec.extraction is McqExtraction.ANSWER_LINE
                )
                else "{}"
            )
            guesses = [
                ("longest_choice", max(options, key=lambda letter: len(options[letter]))),
                ("constant_letter", min(options)),
            ]
            if any(NUMBER.search(option) for option in options.values()):
                guesses.append(("smallest_choice", min(options, key=lambda letter: numeric_option(options[letter]))))
            tests.extend(Probe(name, style.format(letter), letter == correct) for name, letter in guesses)

    tests.extend(
        Probe(probe.name, probe.reply, expectation=probe.expectation)
        for probe in contract_probes(task, quality_profile(family))
    )
    return tuple(tests)


def proof_grader_issues(task: TaskSpec, family: str) -> tuple[str, ...]:
    """Check that a proof receives substantive judge grading."""
    return check_proof_grader(task) if family in PROOF else ()


def judge_review_probes(task: TaskSpec, reference: str, profile: QualityProfile) -> tuple[GraderProbe, ...]:
    """Build the offline review controls for a frozen JudgeSpec and its passing reply."""
    reference = canonical_reply(task) or reference
    if not reference.strip():
        raise ValueError("Judge review needs a nonempty passing reference reply")
    required = contract_probes(task, profile, reference_reply=reference)
    required_names = set(BINARY_NEGATIVE_PROBES.get(profile, ()))
    if profile in {QualityProfile.PROOF, QualityProfile.RESEARCH_CHECKLIST}:
        required_names.update(ENDORSEMENT_PROBES)
    spec = verifyit_spec(task.grader) if isinstance(task.grader, VerifyitGrader) else None
    if isinstance(spec, JudgeSpec) and any(field.expected for field in spec.answer_fields):
        required_names.add(ROUNDED_NUMERIC_FIELDS)
    missing = required_names - {probe.name for probe in required}
    if missing:
        raise ValueError(f"Required judge controls missing: {sorted(missing)}")
    negation = next(
        (probe for probe in required if probe.name == JUDGE_NEGATION),
        GraderProbe(
            JUDGE_NEGATION, judge_claim_reply(task, reference, DISAVOWAL_PREFIX), ProbeExpectation.LESS_THAN_FULL
        ),
    )
    hedge = next(probe for probe in required if probe.name == JUDGE_HEDGE)
    return (
        GraderProbe("blind_template", formatted(task, DRY_ANSWER)),
        negation,
        hedge,
        *(
            probe
            for probe in required
            if probe.name not in {JUDGE_NEGATION, JUDGE_HEDGE}
            and (
                probe.expectation is ProbeExpectation.STRICT_ZERO
                or probe.name in {COMPLETE_PROOF, REFERENCE_SENTENCE, RESEARCH_PROMPT_ONLY, ROUNDED_NUMERIC_FIELDS}
                or probe.name.startswith(FIELD_NEGATION_PROBE)
            )
        ),
    )


def checked_controls(piece: Workpiece, entry: dict) -> tuple[list[dict], Candidate]:
    """Recover measured author controls and the passing reference for this exact submission."""
    submission = piece.submission
    if submission is None or submission.digest != entry["final_digest"]:
        raise ValueError("A submission changed after final screening")
    matching = [item for item in piece.evidence if item.task_digest == submission.digest]
    if not matching:
        raise ValueError("No validation receipt matches the screened submission")
    evidence = matching[-1]
    controls = []
    passing = []
    for measured in evidence.controls:
        control = submission.controls[measured.index]
        grade = measured.grade
        controls.append(
            {
                "index": measured.index,
                "kind": control.kind,
                "expected": asdict(control.expected),
                "outcome": grade.status if grade is not None else None,
                "reward": grade.reward if grade is not None else None,
                "met": measured.met,
            }
        )
        if grade is not None and measured.met and control.kind is ControlKind.POSITIVE:
            passing.append(control.candidate)
    if not passing or len(controls) != len(submission.controls) or any(not row["met"] for row in controls):
        raise ValueError("The screened digest is missing a passing final control set")
    return controls, passing[0]


class UnexpectedProbeReward(ValueError):
    """A complete and digest-bound measurement missed its expected reward."""

    def __init__(self, probe: str, reward: float, message: str):
        super().__init__(f"{message}: {probe}")
        self.probe = probe
        self.reward = reward


def checked_judge_probes(
    receipt: dict,
    final_digest: str,
    author_role: str,
    expected: tuple[GraderProbe, ...],
    *,
    require_pin: bool = False,
) -> list[dict]:
    """Require scored, exact-reply evidence for each judge control."""
    if require_pin and receipt.get("judge_connection") != packet_judge_pin():
        raise ValueError("Judge controls must be measured with the packet's pinned verifier")
    rows = receipt["probes"]
    if (receipt["submission_sha256"], receipt["author_role"], len(rows)) != (final_digest, author_role, len(expected)):
        raise ValueError("Judge control evidence is for a different submission or probe set")
    for row, probe in zip(rows, expected, strict=True):
        if (
            row["probe"] != probe.name
            or row["expected"] != probe.expectation.value
            or row["reply_sha256"] != sha256(probe.reply.encode()).hexdigest()
            or row["status"] != Outcome.GRADED
            or not isinstance(row["reward"], (int, float))
            or not isfinite(row["reward"])
        ):
            raise ValueError(f"Missing matching measured judge control: {probe.name}")
    for row, probe in zip(rows, expected, strict=True):
        if probe.expectation is ProbeExpectation.STRICT_ZERO and row["reward"] > 0.0:
            raise UnexpectedProbeReward(probe.name, row["reward"], "Judge credited a rejected control")
        if probe.expectation is ProbeExpectation.ZERO and row["reward"] > NONZERO_TOLERANCE:
            raise UnexpectedProbeReward(probe.name, row["reward"], "Judge credited a rejected control")
        if probe.expectation is ProbeExpectation.LESS_THAN_FULL and row["reward"] >= 1.0 - NONZERO_TOLERANCE:
            raise UnexpectedProbeReward(probe.name, row["reward"], "Judge gave full credit to a negative control")
        if probe.expectation is ProbeExpectation.FULL and row["reward"] < 1.0 - NONZERO_TOLERANCE:
            raise UnexpectedProbeReward(
                probe.name, row["reward"], "Judge did not award full credit to the reference control"
            )
    return rows


WORKSPACE_CONTROL_REWARDS = {WorkspaceControl.ORACLE: 1.0, WorkspaceControl.NOOP: 0.0}


def checked_workspace_probes(receipt: dict, final_digest: str, author_role: str) -> list[dict]:
    """Require both fresh workspace runs against the exact submitted grader placement."""
    rows = receipt["probes"]
    if (receipt["submission_sha256"], receipt["author_role"], len(rows)) != (
        final_digest,
        author_role,
        len(WORKSPACE_CONTROL_REWARDS),
    ):
        raise ValueError("Workspace controls do not cover the exact submitted task")
    for row, (control, expected) in zip(rows, WORKSPACE_CONTROL_REWARDS.items(), strict=True):
        if row["probe"] != control or row["status"] != Outcome.GRADED or row["verifier_fresh"] is not True:
            raise ValueError(f"Missing a fresh measured workspace control: {control}")
        if row["reward"] != expected:
            raise UnexpectedProbeReward(control, row["reward"], "Workspace control missed expected reward")
    return rows
