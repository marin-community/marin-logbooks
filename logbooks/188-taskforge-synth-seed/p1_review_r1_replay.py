# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Migrate private workpieces to shared VerifyIt grading and replay their controls."""

import argparse
import ast
import asyncio
import json
import os
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from families import ADVERSARY_BYPASS_FAMILIES
from p0_driver import drive, setup_pi
from p1_closed_form import CLOSED_FORMS, packet_closed_form_controls
from p1_decon import exact_review_dispositions, read, write
from p1_quality import VERIFYIT_MODES, choice_verifier, quality_profile, require_judge_commitment
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    NoGrader,
    PlainText,
    StatedFormat,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    judge_spec,
    verifyit_spec,
)
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from taskcompendium.submission import visible_format
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX
from taskforge.model.controls import CONTROLS, ControlKind
from taskforge.model.workpiece import WORKPIECE, Submission
from taskforge.report import quality_report
from taskforge.stages.quality import canonical_reply, visible_checks, visible_text
from taskforge.stages.quality_contract import canonical_proof_spec, grader_contract_findings, uses_script
from taskforge.stages.quality_replay import scalar_reply
from verifyit.candidate import grade_candidate
from verifyit.spec import JudgeSpec, MathSpec, Mode

MATH = ("imo-answerbench", "imo-proofbench")
AGENTIC = frozenset({"tb2", "ot-tblite"})
REPLAY_FAMILIES = AGENTIC | {*MATH, "physics-verified", "ifbench", "livecodebench", "frontierscience-olympiad"}


def inventory(key: StoragePath, output: StoragePath) -> None:
    """Record the V3 grader modes and the interfaces legacy graders depend on."""
    modes = defaultdict(Counter)
    legacy = defaultdict(list)
    for identifier, row in sorted(read(key).items()):
        piece = WORKPIECE.validate_json(StoragePath(row["workpiece"]).read_bytes())
        if piece.submission is None or piece.submission.digest != row["final_digest"]:
            raise ValueError("The V3 validation index changed")
        task = piece.submission.task
        mode = task.grader.mode if isinstance(task.grader, VerifyitGrader) else task.grader.kind
        modes[row["family"]][mode] += 1
        if not uses_script(task):
            continue
        resources = {}
        for resource in task.resources.verifier:
            kinds = []
            if resource.path.endswith(".py"):
                try:
                    tree = ast.parse(resource_bytes(resource))
                except SyntaxError:
                    kinds.append("unparsed")
                else:
                    kinds.extend(sorted({node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}))
            resources[resource.path] = kinds
        legacy[row["family"]].append(
            {
                "id": identifier,
                "wrapper": task.grader.kind,
                "grader_placement": task.grader.placement.kind if task.grader.placement is not None else "host",
                "worker_image": task.environment_requirements.docker_image,
                "verifier_files": resources,
                "reference_available": bool(canonical_reply(task)),
            }
        )
    write(output / "v3-grader-inventory.json", {"modes": modes, "legacy": legacy})
    print("P1_V3_VERIFYIT_INVENTORY", json.dumps(modes, sort_keys=True), flush=True)
    for family in sorted(set(legacy) - {*MATH, "physics-verified"}):
        print("P1_V3_LEGACY_INTERFACE", family, json.dumps(legacy[family], sort_keys=True), flush=True)


def solver_question(task: TaskSpec) -> str:
    return "\n".join(
        event.content for event in task.context.events if isinstance(event, TextMessage) and event.role == "user"
    )


def private_reference(submission: Submission) -> str:
    return canonical_reply(submission.task) or next(
        (control.candidate.reply for control in submission.controls if control.kind is ControlKind.POSITIVE), ""
    )


def migrate(submission: Submission, family: str) -> tuple[TaskSpec, str]:
    task = submission.task
    if family == "physics-verified":
        task = require_judge_commitment(task, family)
    reference = private_reference(submission)
    question = solver_question(task)
    grader = task.grader
    profile = quality_profile(family)
    if family == "imo-proofbench" and reference:
        old_judge = judge_spec(grader)
        spec = canonical_proof_spec(question, reference, old_judge.criteria if old_judge is not None else ())
        grader = verifyit_package(spec).grader
    elif isinstance(grader, VerifyitGrader) and isinstance(spec := verifyit_spec(grader), MathSpec):
        grader = verifyit_package(replace(spec, reject_conflicting_boxes=True), placement=grader.placement).grader
    elif isinstance(grader, VerifyitGrader) and grader.mode == Mode.JUDGE and family != "physics-verified":
        old_judge = verifyit_spec(grader)
        if isinstance(old_judge, JudgeSpec) and family == "imo-answerbench" and (scalar := scalar_reply(reference)):
            grader = verifyit_package(MathSpec(scalar, reject_conflicting_boxes=True)).grader
        else:
            strict = require_judge_commitment(task, family)
            if family in {"imo-answerbench", "frontierscience-olympiad"}:
                if not isinstance(visible_format(strict.answer_format), (PlainText, StatedFormat)):
                    strict = strict.model_copy(update={"answer_format": PlainText()})
            return TaskSpec.model_validate_json(strict.model_dump_json()), "migrated"
    elif not grader_contract_findings(task, profile, verifyit_modes=VERIFYIT_MODES[family]):
        return task, "retained" if task == submission.task else "migrated"
    elif family == "simpleqa-verified" and reference and uses_script(task):
        grader = verifyit_package(JudgeSpec(question=question, references=(reference,))).grader
    elif family == "genomeqa" and uses_script(task) and (choice := choice_verifier(task, reference)) is not None:
        grader = verifyit_package(choice).grader
    elif family == "imo-answerbench" and reference:
        scalar = scalar_reply(reference)
        spec = (
            MathSpec(scalar, reject_conflicting_boxes=True)
            if scalar
            else JudgeSpec(question=question, references=(reference,), exact_gate=False)
        )
        grader = verifyit_package(spec).grader
    else:
        grader = NoGrader(
            reason="The legacy verifier was retired. Rebuild grading from the preserved objective and controls.",
            contract={"verifyit_modes": list(VERIFYIT_MODES[family])},
        )

    oracle = task.resources.oracle
    if reference and not canonical_reply(task):
        oracle = (*oracle, inline_resource("solution/answer.txt", reference.encode()))
    resources = task.resources.model_copy(update={"verifier": (), "oracle": oracle})
    task = task.model_copy(update={"grader": grader, "resources": resources})
    task = require_judge_commitment(task, family)
    if isinstance(task.grader, VerifyitGrader) and task.grader.mode == Mode.JUDGE:
        if family in {"imo-answerbench", "frontierscience-olympiad"}:
            if not isinstance(visible_format(task.answer_format), (PlainText, StatedFormat)):
                task = task.model_copy(update={"answer_format": PlainText()})
    return TaskSpec.model_validate_json(task.model_dump_json()), (
        "author_repair" if isinstance(grader, NoGrader) else "migrated"
    )


def probe_math(key: StoragePath, output: StoragePath) -> None:
    """Compare VerifyIt's former and strict contracts on the frozen V3 math tasks."""
    outcomes = defaultdict(Counter)
    cases = 0
    for row in read(key).values():
        piece = WORKPIECE.validate_json(StoragePath(row["workpiece"]).read_bytes())
        submission = piece.submission
        if submission is None or submission.digest != row["final_digest"]:
            raise ValueError("The V3 validation index changed")
        task = submission.task
        old_spec = verifyit_spec(task.grader) if isinstance(task.grader, VerifyitGrader) else None
        if not isinstance(old_spec, MathSpec) and not (row["family"] == "imo-answerbench" and uses_script(task)):
            continue
        updated, _ = migrate(submission, row["family"])
        spec = verifyit_spec(updated.grader) if isinstance(updated.grader, VerifyitGrader) else None
        if not isinstance(spec, MathSpec):
            outcomes[f'{row["family"]}/migration']["judge_fallback"] += 1
            continue
        cases += 1
        correct = rf"\boxed{{{spec.expected}}}"
        wrong_value = next(
            value for value in ("0", "1", "-1") if grade_candidate(spec, rf"\boxed{{{value}}}", {}).reward == 0.0
        )
        wrong = rf"\boxed{{{wrong_value}}}"
        group = "original" if isinstance(old_spec, MathSpec) else "migrated"
        probes = {
            "correct": correct,
            "wrong_first": f"Either {wrong} or {correct}.",
            "wrong_last": f"Either {correct} or {wrong}.",
            "hedge_plain": f"The answer is {spec.expected} or {wrong_value}.",
        }
        expected_rewards = {"correct": 1.0}
        if isinstance(visible_format(task.answer_format), PlainText):
            probes["unboxed_correct"] = spec.expected
            expected_rewards["unboxed_correct"] = 1.0
        for name, reply in probes.items():
            fresh = grade_candidate(spec, reply, {})
            if fresh.status != "scored" or fresh.reward != expected_rewards.get(name, 0.0):
                raise ValueError(f"Strict VerifyIt math disagrees with the expected {name} probe")
            outcomes[f'{row["family"]}/{group}/strict'][name] += int(fresh.reward != 0)
            if isinstance(old_spec, MathSpec):
                old = grade_candidate(old_spec, reply, {})
                outcomes[f'{row["family"]}/{group}/baseline'][name] += int(old.reward != 0)
        outcomes[f'{row["family"]}/{group}/strict']["count"] += 1
    write(output / "v3-strict-math-probes.json", {"cases": cases, "outcomes": outcomes})
    print("P1_V3_STRICT_MATH_PROBES", cases, json.dumps(outcomes, sort_keys=True), flush=True)


def migrate_closed_form(task: TaskSpec) -> TaskSpec:
    """Set one strict final-answer policy without changing the prompt or grader placement."""
    grader = task.grader
    if not isinstance(grader, VerifyitGrader) or not isinstance(spec := verifyit_spec(grader), CLOSED_FORMS):
        raise ValueError("Closed-form migration requires VerifyIt math, numeric or MCQ")
    strict = (
        replace(spec, reject_conflicting_boxes=True)
        if isinstance(spec, MathSpec)
        else replace(spec, require_single_answer=True)
    )
    return task.model_copy(update={"grader": verifyit_package(strict, placement=grader.placement).grader})


def prepare(
    key: StoragePath,
    output: StoragePath,
    families: frozenset[str],
    phase: str,
    *,
    commitment_only: bool = False,
    script_only: bool = False,
    closed_form_only: bool = False,
    difficulty_target_only: bool = False,
    dispositions: tuple[set[str], set[str]] | None = None,
) -> dict:
    cohorts = defaultdict(list)
    counts = Counter()
    baseline = defaultdict(Counter)
    sources = {}
    unchanged = []
    index = read(key)
    entries = (
        {sha256(row["workpiece"].encode()).hexdigest()[:16]: row for row in index} if isinstance(index, list) else index
    )
    for identifier, row in sorted(entries.items()):
        family = row["family"]
        if family not in families:
            continue
        if dispositions is not None and (row["final_digest"] in dispositions[0] or row["proposal"] in dispositions[1]):
            counts[family, "review_drop"] += 1
            continue
        piece = WORKPIECE.validate_json(StoragePath(row["workpiece"]).read_bytes())
        submission = piece.submission
        if submission is None or submission.digest != row["final_digest"]:
            raise ValueError("The V3 validation index changed")
        task = submission.task
        is_judge = isinstance(task.grader, VerifyitGrader) and task.grader.mode == Mode.JUDGE
        if (
            (commitment_only and not is_judge)
            or (script_only and not uses_script(task))
            or (difficulty_target_only and (piece.difficulty is None or piece.difficulty.band.name != "TOO_EASY"))
            or (
                closed_form_only
                and (
                    not isinstance(task.grader, VerifyitGrader)
                    or not isinstance(verifyit_spec(task.grader), CLOSED_FORMS)
                )
            )
        ):
            unchanged.append(row)
            counts[family, "unmodified"] += 1
            continue
        profile = quality_profile(family)
        baseline[family].update(
            finding.rule
            for check in visible_checks(task, visible_text(task), document_only=False, profile=profile)
            for finding in check.findings
        )
        baseline[family].update(
            finding.rule for finding in grader_contract_findings(task, profile, enforce_scripts=True)
        )
        if difficulty_target_only:
            task, state = submission.task, "targeted"
        elif closed_form_only:
            task, state = migrate_closed_form(task), "migrated"
            if findings := grader_contract_findings(task, profile, verifyit_modes=VERIFYIT_MODES[family]):
                baseline[family].update(finding.rule for finding in findings)
                counts[family, "author_repair"] += 1
                continue
            assert isinstance(task.grader, VerifyitGrader)
            summary = {"checker": task.grader.mode, "settings": task.grader.parameters}
            try:
                packet_closed_form_controls(task, summary, private_reference(submission))
            except ValueError as error:
                baseline[family][str(error)] += 1
                counts[family, "author_repair"] += 1
                continue
        else:
            task, state = migrate(submission, family)
        source = output / "replay-inputs" / family
        task_path = source / (identifier + TASK_SUFFIX)
        task_path.write_text(task.model_dump_json())
        (source / (identifier + CONTROLS_SUFFIX)).write_bytes(CONTROLS.dump_json(submission.controls))
        image = task.environment_requirements.docker_image if phase == "agentic" else None
        if phase == "agentic" and image is None:
            raise ValueError("A workspace-state replay requires the existing pinned task image")
        cohorts[family, row["author_role"], image].append(str(task_path))
        counts[family, state] += 1
        sources[str(task_path)] = {
            "workpiece": row["workpiece"],
            "final_digest": row["final_digest"],
            "original_mode": submission.task.grader.kind,
            "proposal": row.get("proposal"),
        }

    if not cohorts:
        raise ValueError("The verified V3 index has no tasks for this migration")
    receipt = {
        "static_findings_by_family": baseline,
        "graders_by_family": {f"{family}/{state}": n for (family, state), n in counts.items()},
    }
    write(output / "reexport-receipt.json", {**receipt, "sources": sources})
    if commitment_only or script_only or closed_form_only or difficulty_target_only:
        write(output / "unmodified-index.json", unchanged)
    if difficulty_target_only:
        targeted = Counter({family: count for (family, state), count in counts.items() if state == "targeted"})
        print("P1_TARGET_REPLAY_INPUTS", json.dumps(targeted, sort_keys=True), flush=True)
    print("P1_R1_VERIFYIT_MIGRATION", receipt, flush=True)
    return cohorts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("key", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--probe-math", action="store_true")
    parser.add_argument("--phase", choices=("chat", "agentic"), default="chat")
    parser.add_argument("--families", choices=sorted(VERIFYIT_MODES), nargs="+")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--commitment-only", action="store_true", help="Replay only JudgeSpecs in an accepted index")
    scope.add_argument("--script-only", action="store_true", help="Migrate only script graders in an accepted index")

    scope.add_argument("--closed-form-only", action="store_true", help="Replay strict closed-form modes")
    scope.add_argument("--difficulty-target-only", action="store_true", help="Run optional hardening on easy accepts")
    parser.add_argument("--review-dispositions", type=StoragePath)
    parser.add_argument("--chat-concurrency", type=int, default=2)
    parser.add_argument("--wave", default="r1-verifyit-replay-v1")
    args = parser.parse_args()
    if args.chat_concurrency < 1:
        parser.error("Chat concurrency must be positive")
    if args.probe_math:
        probe_math(args.key, args.output)
        return
    if args.inventory:
        inventory(args.key, args.output)
        return
    allowed = AGENTIC if args.phase == "agentic" else REPLAY_FAMILIES - AGENTIC
    if (
        args.commitment_only or args.script_only or args.closed_form_only or args.difficulty_target_only
    ) and args.phase == "chat":
        allowed = frozenset(VERIFYIT_MODES) - AGENTIC
        if not args.families:
            parser.error("Select the families in the accepted replay index")
    families = frozenset(args.families) if args.families else allowed
    if not families <= allowed:
        parser.error("Selected families must be in the requested phase")
    cohorts = prepare(
        args.key,
        args.output,
        families,
        args.phase,
        commitment_only=args.commitment_only,
        script_only=args.script_only,
        closed_form_only=args.closed_form_only,
        difficulty_target_only=args.difficulty_target_only,
        dispositions=(
            exact_review_dispositions(args.root / "p1", args.review_dispositions) if args.review_dispositions else None
        ),
    )
    if args.prepare_only:
        return
    os.environ["GLM_RELAY_JOB"] = "/serve/teacher-deepseek-west-188"
    with TemporaryDirectory(prefix="taskforge-188-review-r1-") as directory:
        if args.phase == "agentic":
            setup_pi(Path(directory))
        asyncio.run(
            drive(
                args.root,
                args.output,
                cohorts,
                Path(directory),
                args.phase,
                False,
                False,
                None,
                False,
                stage="p1",
                wave=args.wave,
                chat_concurrency=args.chat_concurrency,
                adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES,
                quality_checks=True,
            )
        )

    (args.output / "quality-report.json").write_bytes(asyncio.run(quality_report(str(args.output), None)))


if __name__ == "__main__":
    main()
