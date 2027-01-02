# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression fixtures for shared P1 generation and grading contracts."""

import json
import re
import sys
from hashlib import sha256
from random import Random
from types import SimpleNamespace

import pytest
from export import with_oracle_answer
from p1_1405_author_publish import longbench_screen_rows
from p1_closed_form import packet_answer_reward
from p1_direct_materialization import stage_native_input
from p1_grader_probes import PACKET_JUDGE_MODEL
from p1_livecodebench_native import (
    chat_task,
    controlled_task,
    held_inputs,
    oracle_program,
    parse_oracle_program,
)
from p1_livecodebench_native import main as livecodebench_main
from p1_longbench_blind import task_control
from p1_quality import balanced_choices, pilot_verifyit_modes, prompt_findings, verifier_prompt_template
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_round_seven import blind_admitted
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import NetworkPolicy
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    verifyit_spec,
)
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from taskforge.driver import WORKPIECE
from taskforge.lowering import requirements
from taskforge.model.controls import CONTROLS, Candidate, Control, ControlKind, RewardBand
from taskforge.model.quality import QualityProfile
from taskforge.model.review import ControlResult, ValidationResult
from taskforge.model.workpiece import Repaired, Submission, Terminal, Workpiece
from taskforge.policy import GRADER_BASE_IMAGE, Prompt
from taskforge.stages.quality import read_choices
from taskforge.stages.quality_contract import RESEARCH_PROMPT_ONLY_FILE, prepare_binary_judge_draft
from taskforge.stages.stdio_samples import samples_in_prompt, samples_match_cases, stdio_case_bytes
from taskforge.stages.workspace_contract import workspace_contract_findings
from verifyit.candidate import grade_candidate
from verifyit.modes.grade_workspace_state import read_assertions
from verifyit.spec import ExactSpec, MathSpec, MathType, McqSpec, StdioSpec


def task_with(prompt, verifier):
    return TaskSpec(
        id="p1-regression",
        source=Source(dataset="p1-regression", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(verifier).grader,
    )


def test_only_grounding_families_may_restrict_prior_knowledge():
    prompt = "Use only the document. This is a self-contained exercise."
    task = task_with(prompt, ExactSpec(expected=("A supported finding.",)))

    assert {item.rule for item in prompt_findings(task, "facts-grounding-v2")} == {"visible_evaluation_cue"}
    assert {item.rule for item in prompt_findings(task, "physics-verified")} == {"visible_evaluation_cue", "background_knowledge_restriction"}
    normal = task_with("Explain the two observations in the passage.", ExactSpec(expected=("Two observations.",)))
    assert not prompt_findings(normal, "physics-verified")


def test_author_workspace_grader_example_passes_the_workspace_preflight():
    image = "registry.test/worker@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"
    modes = pilot_verifyit_modes("ot-tblite", image)
    assert modes == ("workspace_state", "script")
    assert "pytest" in pilot_verifyit_modes("ds-1000", image)
    rendered = Prompt(verifier_prompt_template("ot-tblite", modes)).render()
    grader_json = rendered.split("```json\n", 1)[1].split("\n```", 1)[0]
    task = task_with("Create the result file at /workspace/result.", ExactSpec(expected=("done",)))
    task = task.model_copy(
        update={
            "answer_type": AnswerType.WORKSPACE_STATE,
            "environment_requirements": EnvironmentRequirements(
                working_directory="/workspace", network=NetworkPolicy.DENY
            ),
            "grader": VerifyitGrader.model_validate_json(grader_json),
            "labels": {"workspace_inputs": "[]"},
            "resources": ResourceGroups(
                oracle=(inline_resource("solution/oracle.sh", b"touch result"),),
                verifier=(inline_resource("workspace-state.json", b'[{"kind":"file","path":"result"}]'),),
            ),
        }
    )
    assert workspace_contract_findings(task) == ()


def test_research_author_brief_renders_the_required_private_control_path():
    rendered = Prompt(verifier_prompt_template("frontierscience-research", ("judge",))).render()
    grader = VerifyitGrader.model_validate_json(rendered.split("```json\n", 1)[1].split("\n```", 1)[0])
    spec = verifyit_spec(grader)

    assert "resources.oracle" in rendered
    assert RESEARCH_PROMPT_ONLY_FILE in rendered
    assert "judge.failed_criteria" in rendered
    assert "exact contents of each of these two files" in rendered
    assert spec.rubric == "checklist"
    assert spec.criteria
    assert spec.require_claim_endorsement and spec.require_committed_answer


def test_numeric_olympiad_brief_does_not_offer_a_judge_fallback():
    numeric = Prompt(verifier_prompt_template("frontierscience-olympiad", ("math", "numeric"))).render()
    general = Prompt(verifier_prompt_template("frontierscience-olympiad", ("math", "numeric", "judge"))).render()

    assert "one final scalar" in numeric
    assert "Leave grader.placement unset" in numeric
    assert "JudgeSpec fallback" not in numeric
    assert "JudgeSpec fallback" in general


def test_physics_brief_models_a_complete_named_reply():
    rendered = Prompt(verifier_prompt_template("physics-verified", ("judge",))).render()
    sample = re.search(r"canonical answer as one object, for example (\{[^}]+\})", rendered)

    assert json.loads(sample[1]) == {"spatial_rate": 2.375, "trend": "The mode shifts upward."}
    assert "grade tool reply, solution/answer.txt and positive control" in rendered


def test_physics_exact_pair_grades_both_ordered_quantities(tmp_path):
    rendered = Prompt(verifier_prompt_template("physics-verified", ("math",))).render()
    grader_json, controls_json = re.findall(r"```json\n(.*?)\n```", rendered, re.DOTALL)
    grader = VerifyitGrader.model_validate_json(grader_json)
    spec = verifyit_spec(grader)
    assert isinstance(spec, MathSpec) and spec.math_type == MathType.TUPLE
    task = task_with("Give only the final answer as an ordered pair on the last line.", spec)

    controls = CONTROLS.validate_json(controls_json)
    assert [control.kind for control in controls] == [ControlKind.POSITIVE, *([ControlKind.NEGATIVE] * 3)]
    for control in controls:
        reward = packet_answer_reward(task, spec, control.candidate.reply, tmp_path)
        assert control.expected.met_by(GradeResult(Outcome.GRADED, reward))
    assert packet_answer_reward(task, spec, "(0.5, 1.5)", tmp_path) == 1
    assert packet_answer_reward(task, spec, "(1.5, 0.5)", tmp_path) == 0
    assert packet_answer_reward(task, spec, r"\boxed{(3/2,1/2)} or \boxed{(1/2,3/2)}", tmp_path) == 0


@pytest.mark.parametrize(("family", "option_count"), [("gpqa-diamond", 4), ("supergpqa-2500", 8)])
def test_mcq_author_grader_example_accepts_one_committed_key(family, option_count):
    rendered = Prompt(verifier_prompt_template(family, ("mcq",))).render()
    grader = VerifyitGrader.model_validate_json(rendered.split("```json\n", 1)[1].split("\n```", 1)[0])
    spec = verifyit_spec(grader)

    assert spec.options == option_count
    assert grade_candidate(spec, r"\boxed{D}", {}).reward == 1
    assert grade_candidate(spec, r"\boxed{A} or \boxed{D}", {}).reward == 0


def test_answerbench_author_grader_example_rejects_competing_integers():
    rendered = Prompt(verifier_prompt_template("imo-answerbench", ("math",))).render()
    grader = VerifyitGrader.model_validate_json(rendered.split("```json\n", 1)[1].split("\n```", 1)[0])
    spec = verifyit_spec(grader)

    assert grade_candidate(spec, "42", {}).reward == 1
    assert grade_candidate(spec, "41", {}).reward == 0
    assert grade_candidate(spec, r"\boxed{41} or \boxed{42}", {}).reward == 0


def test_facts_author_grader_example_lowers_to_binary_with_its_reference():
    rendered = Prompt(verifier_prompt_template("facts-grounding-v2", ("judge",))).render()
    grader = VerifyitGrader.model_validate_json(rendered.split("```json\n", 1)[1].split("\n```", 1)[0])
    task = task_with("Summarize the two recorded outcomes in the supplied decision.", ExactSpec(expected=("draft",)))
    task = task.model_copy(update={"grader": grader})

    canonical = prepare_binary_judge_draft(task, QualityProfile.FACTS_GROUNDING)
    source = verifyit_spec(grader)
    lowered = verifyit_spec(canonical.grader)

    assert lowered.label_scores == {"PASS": 1.0, "FAIL": 0.0}
    assert lowered.references == source.references
    assert lowered.criteria == source.criteria
    assert lowered.require_committed_answer


def test_livecodebench_brief_example_matches_its_fresh_stdio_contract(tmp_path, monkeypatch):
    rendered = Prompt(verifier_prompt_template("livecodebench", ("stdio",))).render()
    grader = VerifyitGrader.model_validate_json(rendered.split("```json\n", 1)[1].split("\n```", 1)[0])
    _, heading, samples = rendered.partition("### Sample Input 1")
    task = task_with(heading + samples, ExactSpec(expected=("5",)))
    task = task.model_copy(update={
        "grader": grader,
        "resources": ResourceGroups(verifier=(
            inline_resource("cases/input_1.txt", b"2 3\n"),
            inline_resource("cases/output_1.txt", b"5\n"),
        )),
    })
    spec = verifyit_spec(grader)

    assert isinstance(spec, StdioSpec)
    samples = samples_in_prompt(task)
    assert samples == ((b"2 3\n", b"5\n"),)
    assert samples_match_cases(task, spec, samples)

    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "input_1.txt").write_bytes(b"4 9\n")
    (cases / "output_1.txt").write_bytes(b"13\n")
    monkeypatch.chdir(tmp_path)
    construction = rendered.split("```python\n", 1)[1].split("\n```", 1)[0]
    generated = {}
    exec(construction, generated)
    task = task.model_copy(update={
        "context": ConversationInput(events=(TextMessage(role="user", content=generated["visible_sample"]),)),
        "resources": ResourceGroups.model_validate({"verifier": generated["sample_resources"]}),
    })
    samples = samples_in_prompt(task)
    assert samples == ((b"4 9\n", b"13\n"),)
    assert samples_match_cases(task, spec, samples)


@pytest.mark.asyncio
async def test_longbench_final_control_solves_only_the_last_question(monkeypatch):
    source = "A. Inventory log\nEarlier entries have incomplete temperature records."
    question = "Which entry resolves both gaps?\n\nA. First entry\nB. Last entry\nC. Middle entry\nD. None"
    task = task_with(question, McqSpec(expected="b", options=4, require_single_answer=True))
    task = task.model_copy(update={
        "context": ConversationInput(events=(TextMessage(role="user", content=source), *task.context.events)),
    })
    guesses = iter("BBCBD")
    received = []

    async def sample(_client, prompt):
        received.append(prompt)
        return next(guesses)

    monkeypatch.setattr("p1_longbench_blind.sample_choice", sample)
    receipt = await task_control(None, task, source, "final-digest")

    assert read_choices(task).valid
    assert received == [question] * 5
    assert receipt["submission_sha256"] == "final-digest"
    assert receipt["correct"] == 3
    assert not blind_admitted(receipt)
    assert (await task_control(None, task, "Source missing from solver context", "final-digest"))["status"] == (
        "missing_document"
    )


def test_longbench_authoring_recipe_copies_the_screened_document_verbatim(tmp_path, monkeypatch):
    seed_path = tmp_path / "evidence.json"
    document = "\nSource table\nA. 3.2 ± 0.4 µm\r\n\nB. 6.1 µm\n"
    seed_path.write_text(json.dumps({"document": document}), encoding="utf-8")
    question = "Which observation changes under both conditions?\nA. First\nB. Last\nC. Both\nD. Neither"
    prompt = Prompt(verifier_prompt_template("longbench-v2", ("mcq",))).render()
    recipe = prompt.split("```python\n", 1)[1].split("\n```", 1)[0]
    monkeypatch.chdir(tmp_path)
    exec(recipe.replace(repr("/seed/evidence.json"), repr(str(seed_path))), {
        "task": {},
        "question_with_choices": question,
    })
    assert json.loads((tmp_path / "task.json").read_text(encoding="utf-8"))["context"]["events"] == [
        {"role": "user", "content": document},
        {"role": "user", "content": question},
    ]


def test_projected_longbench_rows_reuse_only_digest_bound_document_free_controls(tmp_path):
    root = StoragePath(str(tmp_path))
    path = root / "parent" / "no-document" / "digest.json"
    receipt = {
        "provider": "Together", "model": PACKET_JUDGE_MODEL, "submission_sha256": "digest",
        "status": "graded", "trials": 5, "choices": list("CCBAD"), "correct": 2,
    }
    path.write_text(json.dumps(receipt))
    row = {"final_digest": "digest", "no_document_control": str(path)}

    assert longbench_screen_rows(root / "projection", [row], measure=False) == [row]
    path.write_text(json.dumps({**receipt, "submission_sha256": "other"}))
    with pytest.raises(ValueError, match="differs from its digest"):
        longbench_screen_rows(root / "projection", [row], measure=False)


def test_native_coding_oracle_requires_one_parseable_python_program():
    program = "print(int(input()) + 1)"
    assert parse_oracle_program(program) == program
    assert parse_oracle_program(f"```python\n{program}\n```") == program
    assert parse_oracle_program(f"```python\n{program}\n```\n\n```python\nprint(0)\n```") is None
    assert parse_oracle_program("def unfinished(") is None
    assert parse_oracle_program(None) is None


@pytest.mark.asyncio
async def test_native_coding_oracle_retries_truncation_with_a_larger_output_budget():
    task = task_with("Read an integer and print it.", ExactSpec(expected=("fixture",)))
    seen = []
    replies = iter((
        SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="print(0)")),
        SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="print(int(input()))")),
    ))

    async def complete(**request):
        seen.append((request["max_tokens"], request["extra_body"]["reasoning_effort"]))
        return SimpleNamespace(choices=[next(replies)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    assert await oracle_program(client, task) == "print(int(input()))"
    assert seen == [(8192, "high"), (16384, "high")]


@pytest.mark.parametrize(
    ("runtime", "verdict", "message"),
    [
        ("old-runtime", "INDEPENDENT", "screened canary on identical pins"),
        ("fixed", None, "screened canary on identical pins"),
        ("fixed", "INDEPENDENT", "part of the pilot's accepted roster"),
    ],
)
def test_native_coding_scale_requires_a_screened_published_canary(tmp_path, monkeypatch, runtime, verdict, message):
    pilot = tmp_path / "p1" / "fresh-v11"
    pilot.mkdir(parents=True)
    (pilot / "launch.json").write_text(json.dumps({"packet_sha256": FINAL_PACKET_SHA}))
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({
        "family": "livecodebench", "runtime": runtime, "packet_sha256": FINAL_PACKET_SHA,
        "items": [{"final_digest": "a-digest", "l2_verdict": verdict}],
    }))
    monkeypatch.setattr("p1_livecodebench_native.effective_slots", lambda _: {})
    monkeypatch.setattr("p1_livecodebench_native.abandoned_slots", lambda *_: [("slot", "available")])
    monkeypatch.setattr(sys, "argv", [
        "livecodebench", str(tmp_path), "fixed", "unused-manifest", str(tmp_path / "output"),
        "--scale-from", str(receipt),
    ])

    with pytest.raises(ValueError, match=message):
        livecodebench_main()


def test_fresh_native_coding_wave_skips_prior_oracle_attempts_without_proposals(tmp_path, monkeypatch):
    root = StoragePath(str(tmp_path))
    pilot = root / "p1/fresh-v11"
    (pilot / "launch.json").write_text(json.dumps({"packet_sha256": FINAL_PACKET_SHA}))
    output = pilot / "direct-materialization/livecodebench/next"
    previous = output.parent / "previous" / "oracle-source.json"
    previous.write_text(json.dumps({"references": [
        {"seed_id": "unparsed", "parsed": False},
        {"seed_id": "parsed", "parsed": True},
    ]}))
    seeds = [
        {"seed_id": seed, "source_id": "TaskTrove:laion__codeforces-v3", "text": "Exercise"}
        for seed in ("unparsed", "parsed", "fresh")
    ]
    selected = []

    def pinned_tasks(rows):
        selected.extend(row["seed_id"] for row in rows)
        return ()

    monkeypatch.setattr("p1_livecodebench_native.used_sources", lambda *_: set())
    monkeypatch.setattr("p1_livecodebench_native.effective_slots", lambda _: {})
    monkeypatch.setattr("p1_livecodebench_native.abandoned_slots", lambda *_: [("slot", "available")])
    monkeypatch.setattr("p1_livecodebench_native.qualified_seed_rows", lambda *_: seeds)
    monkeypatch.setattr("p1_livecodebench_native.pinned_tasks", pinned_tasks)
    monkeypatch.setattr(sys, "argv", ["livecodebench", str(root), "fixed", "manifest", str(output)])

    livecodebench_main()

    assert selected == ["fresh"]


def test_native_coding_chat_keeps_every_source_case_and_exposes_one_sample(tmp_path):
    prompt = "Read an integer and print twice its value.\nWrite your program to /app/solution.py."
    spec = StdioSpec(command="python3 solution.py", cases="cases", workspace="/app")
    source_grader = verifyit_package(
        spec, placement=GraderMachine(environment=requirements(image=GRADER_BASE_IMAGE, workdir="/app"))
    ).grader
    original = task_with(prompt, ExactSpec(expected=("fixture",))).model_copy(update={"grader": source_grader})
    cases = tuple(
        file
        for index in range(1, 6)
        for file in (
            inline_resource(f"cases/input_{index}.txt", f"{index}\n".encode()),
            inline_resource(f"cases/output_{index}.txt", f"{2 * index}\n".encode()),
        )
    )
    original = original.model_copy(update={"resources": ResourceGroups(verifier=cases)})
    result = chat_task(original, "fixture")
    assert result is not None
    task, public = result
    native = verifyit_spec(task.grader)
    assert isinstance(native, StdioSpec)
    assert stdio_case_bytes(task, native) == stdio_case_bytes(original, spec)
    assert samples_in_prompt(task) == ((b"1\n", b"2\n"),)
    assert "/app/solution.py" not in task.context.events[0].content
    task, controls = controlled_task(task, "print(2 * int(input()))", public)
    assert resource_bytes(task.resources.oracle[0]) == controls[0].candidate.reply.encode()
    assert controls[1].candidate.reply == "print('2\\n', end='')"
    too_few = original.model_copy(update={"resources": ResourceGroups(verifier=cases[:2])})
    assert chat_task(too_few, "fixture") is None
    scaffolding = original.model_copy(update={
        "context": ConversationInput(events=(TextMessage(
            role="user", content=f"Use the reference example below.\n{prompt}",
        ),)),
    })
    assert chat_task(scaffolding, "fixture") is None

    root = StoragePath(str(tmp_path))
    seed = root / "seed.json"
    seed.write_text('{"seed_id":"pinned"}')
    draft = Submission(task, controls, "")
    piece = Workpiece(task.id, Repaired(draft), submission=draft, terminal=Terminal.HELD)
    checkpoint = root / "workpiece.json"
    checkpoint.write_bytes(WORKPIECE.dump_json(piece))
    path = stage_native_input(root, task, controls)
    receipt = root / "receipt.json"
    receipt.write_text(json.dumps({
        "family": "livecodebench", "runtime": "fixed", "packet_sha256": FINAL_PACKET_SHA,
        "items": [{
            "terminal": "held", "seed_evidence": str(seed), "seed_sha256": sha256(seed.read_bytes()).hexdigest(),
            "proposal": "example-proposal", "stratum": "testing", "input": str(path), "workpiece": str(checkpoint),
        }],
    }))
    [replay] = held_inputs(receipt, "fixed", [("slot", "available")])
    assert replay.task == task and replay.controls == controls
    seed.write_text('{"seed_id":"changed"}')
    with pytest.raises(ValueError, match="source differs"):
        list(held_inputs(receipt, "fixed", [("slot", "available")]))


def test_recall_author_brief_keeps_the_screened_transcript_and_exact_grader():
    rendered = Prompt(verifier_prompt_template("mrcr", ("exact",))).render()

    assert "context.events" in rendered
    assert "preserving every role, reply and final user request verbatim" in rendered
    assert "grader.parameters.required_prefix" in rendered


def test_workspace_brief_uses_assertion_feedback_and_finishes_controls():
    rendered = Prompt(verifier_prompt_template("tb2", ("workspace_state",))).render()

    payloads = (json.loads(block) for block in re.findall(r"```json\n(.*?)\n```", rendered, flags=re.S))
    manifest = next(payload for payload in payloads if isinstance(payload, list))
    resources = {"workspace-state.json": json.dumps(manifest).encode(), "expected/result.json": b'{"value": 1}'}
    directory, output, missing = read_assertions("workspace-state.json", lambda path: resources[str(path)])

    assert directory.entries == {"result.json"}
    assert output.mode == 0o600 and output.compare_json
    assert missing.kind == "absent"
    assert "grader_checks" in rendered


def test_ifbench_brief_uses_reply_only_grading_and_constraint_feedback():
    rendered = Prompt(verifier_prompt_template("ifbench", ("ifeval",))).render()

    assert "plain_text" in rendered
    assert "no solver tools" in rendered
    assert "constraint_verdicts" in rendered


def test_choice_placement_and_source_copy_check():
    choices, key = balanced_choices(
        "45 meters", ["42 meters", "49 meters", "51 meters"], excerpt="", rng=Random(1), key_index=2
    )
    assert key == "C" and choices[2] == "45 meters"
    phrase = "the measured current remained the same after cooling the sample"
    with pytest.raises(ValueError, match="restates"):
        balanced_choices(
            phrase,
            [
                "the measured current increased slightly during cooling of the sample",
                "the measured current decreased slightly when the cooling process began",
            ],
            excerpt=f"During the run {phrase} and pressure remained fixed.",
            rng=Random(1),
            key_index=1,
        )


@pytest.mark.parametrize(("canonical", "kept"), [("7.0000", True), ("7.00", False)])
def test_oracle_export_requires_the_authored_reply_to_match_a_passing_control(canonical, kept):
    task = task_with("Return the answer with exactly four decimal digits.", ExactSpec(expected=("7", "7.0000")))
    task = task.model_copy(
        update={"resources": ResourceGroups(oracle=(inline_resource("solution/answer.txt", canonical.encode()),))}
    )
    expectation = RewardBand(Outcome.GRADED, reward_min=1)
    controls = tuple(Control(Candidate(reply), expectation, ControlKind.POSITIVE) for reply in ("7", "7.0000"))
    submission = Submission(task, controls, "")
    evidence = ValidationResult(
        submission.digest,
        (),
        tuple(ControlResult(index, GradeResult(Outcome.GRADED, 1.0), True, None) for index in range(2)),
        (),
    )
    workpiece = Workpiece(task.id, Repaired(submission), submission=submission, evidence=(evidence,))
    entry = {"workpiece": "audit-example", "roles": {"author": {"revision": "1"}, "validation_judge": {"revision": "2"}}}

    exported = with_oracle_answer(workpiece, entry)

    if kept:
        assert resource_bytes(exported.resources.oracle[0]) == b"7.0000"
        assert json.loads(exported.labels["taskforge.oracle_provenance"])["control_index"] == 1
    else:
        assert not exported.resources.oracle
        assert exported.labels["oracle_absent"] == "true"
