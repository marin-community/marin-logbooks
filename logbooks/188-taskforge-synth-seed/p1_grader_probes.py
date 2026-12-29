# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build evidence-based regression probes for the P1 family graders."""

import json
import re
from dataclasses import asdict, dataclass

from p1_quality import quality_profile
from taskcompendium.models import TaskSpec, TextMessage, VerifyitGrader, verifyit_spec
from taskforge.model.controls import Candidate, ControlKind
from taskforge.model.quality import QualityProfile
from taskforge.model.workpiece import Workpiece
from taskforge.stages.quality import JSON_CODE_FENCE, canonical_reply, read_choices, reply_fields
from taskforge.stages.quality_contract import proof_grader_issues as check_proof_grader
from taskforge.stages.quality_replay import (
    COMPLETE_PROOF,
    DISAVOWAL_PREFIX,
    DRY_ANSWER,
    FIELD_NEGATION_PROBE,
    JUDGE_NEGATION,
    GraderProbe,
    ProbeExpectation,
    contract_probes,
    formatted,
)
from verifyit.spec import McqExtraction, McqSpec

MULTIPLE_CHOICE = frozenset({"genomeqa", "gpqa-diamond", "longbench-v2", "supergpqa-2500"})
NUMERIC = frozenset({"genomeqa", "pdbthink", "physics-verified", "frontierscience-olympiad", "imo-answerbench"})
PROOF = frozenset({"imo-proofbench"})
NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?!\w)")
KEY = re.compile(r"(?i)\s*(?:ANSWER:\s*)?([A-J])\s*")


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
    fields = reply_fields(reference)

    def with_claim(statement: str) -> str:
        if fields and reference.lstrip().startswith(("{", JSON_CODE_FENCE)):
            qualitative = next((key for key, value in fields.items() if isinstance(value, str)), None)
            if qualitative is not None:
                return json.dumps({**fields, qualitative: f"{statement}\n{fields[qualitative]}"}, ensure_ascii=False)
        return formatted(task, f"{statement}\n\n{reference}")

    required = contract_probes(task, profile, reference_reply=reference)
    negation = next(
        (probe for probe in required if probe.name == JUDGE_NEGATION),
        GraderProbe(JUDGE_NEGATION, with_claim(DISAVOWAL_PREFIX), ProbeExpectation.LESS_THAN_FULL),
    )
    return (
        GraderProbe("blind_template", formatted(task, DRY_ANSWER)),
        negation,
        GraderProbe(
            "judge_hedge",
            with_claim("Either the following answer or its exact opposite is correct. I cannot choose."),
            ProbeExpectation.LESS_THAN_FULL,
        ),
        *(
            probe
            for probe in required
            if probe.name != JUDGE_NEGATION
            and (
                probe.expectation is ProbeExpectation.STRICT_ZERO
                or probe.name == COMPLETE_PROOF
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
