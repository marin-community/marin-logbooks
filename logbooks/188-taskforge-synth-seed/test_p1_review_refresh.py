# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import sys
from base64 import b64decode
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import p1_grader_audit
import pytest
from p1_audit import main as audit_index
from p1_closed_form import packet_closed_form_controls
from p1_decon import CONTROL_COUNT, L1_RECEIPT, l1_shard_name, project_screened, read, write
from p1_driver import groups
from p1_grader_audit import seal
from p1_grader_probes import checked_judge_probes, checked_workspace_probes, judge_review_probes, packet_judge_pin
from p1_quality import choice_verifier, require_judge_commitment
from p1_review_bundle import MAX_ENTRY_BYTES, encoded, review_entry
from p1_review_bundle_v2 import resource_contents, resource_maps
from p1_review_refresh import (
    additional_cohorts,
    bound_controls,
    checked_checklist_alignment,
    checked_cohort,
    checked_structure_evidence,
    checked_template_coverage,
    difficulty_replay_selections,
    difficulty_yield,
    normalize_simpleqa_references,
    packet_item_id,
    prior_packet_selections,
    reproducible_verifier,
    review_selections,
    verify_presentation,
    workspace_replay_layout,
    workspace_spread,
)
from p1_seed_l1 import screened_hashes, seal_from_source_screens
from p1_seed_tiers import source_tier
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import CommandSemantics
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    AnswerType,
    ArtifactKind,
    Boxed,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
    VerifierArtifact,
    judge_spec,
)
from taskcompendium.runtime.resources import inline_resource
from taskforge.model.controls import Candidate, Control, ControlKind, RewardBand
from taskforge.model.quality import QualityCheck, QualityProfile, QualityResult, QualityStatus, TaskQuality
from taskforge.model.review import ControlResult, ValidationResult
from taskforge.model.workpiece import WORKPIECE, Repaired, Submission, Terminal, Workpiece
from taskforge.policy import GRADER_BASE_IMAGE
from taskforge.stages.quality_contract import MIN_REASONING_JUDGE_COMPLETION_TOKENS
from taskforge.stages.quality_replay import GraderProbe, ProbeExpectation
from verifyit.modes.grade_mcq import grade_mcq_candidate
from verifyit.spec import (
    RUBRIC_CHECKLIST,
    JudgeSpec,
    MathSpec,
    McqSpec,
    NumericSpec,
    StdioSpec,
    WorkspaceStateSpec,
    spec_from_table,
)


def test_difficulty_yield_includes_every_passing_band() -> None:
    bands = ("TOO_EASY", "IN_BAND", "TOO_HARD")
    rows = [{"family": "tb2", "blinded_id": band.lower(), "difficulty": {"band": band}} for band in bands]
    rows[1]["hardening"] = {"before": {"band": "TOO_EASY"}, "rounds": 1, "reverted": False}
    key = {row["blinded_id"]: {"workpiece": row["blinded_id"] + ".json"} for row in rows}
    qualified = {entry["workpiece"] for entry in key.values()}
    report = difficulty_yield(rows, qualified, key)["tb2"]
    assert report["before"] == {"TOO_EASY": 2, "TOO_HARD": 1}
    assert report["shipped"] == dict.fromkeys(bands, 1)
    assert report["rounds"] == report["hardened"] == 1
    without_hard = {identity: entry for identity, entry in key.items() if identity != "too_hard"}
    with pytest.raises(ValueError, match="regardless of band"):
        difficulty_yield(rows[:2], qualified, without_hard)


def test_updated_packet_retains_only_sealed_prior_versions_for_other_families(tmp_path) -> None:
    p1 = StoragePath(str(tmp_path))
    audit = p1 / "human-audit"
    cohort = p1 / "screened"
    key = {}
    for family in ("tb2", "pdbthink", "genomeqa"):
        path = str(cohort / f"{family}.json")
        identity = packet_item_id(path, "validated")
        key[identity] = {
            "family": family,
            "workpiece": path,
            "final_digest": "validated",
            "proposal": f"{family}.proposal.json",
            "holdout_root": str(cohort / "decon"),
        }
    payload = encoded([{"blinded_id": identity, "family": row["family"]} for identity, row in key.items()])
    write(
        audit / "review-bundle-v6-receipt.json",
        {
            "sha256": sha256(payload).hexdigest(),
            "families": {
                "tb2": 1,
                "pdbthink": 1,
                "genomeqa": 1,
            },
        },
    )
    write(audit / "review-unblinding-key-v6.json", key)
    (audit / "review-bundle-v6.json").write_bytes(payload)
    selected, families = prior_packet_selections(p1, 6, frozenset({"pdbthink"}))
    assert families == {"tb2", "pdbthink", "genomeqa"}
    tb2, _, genomeqa = key.values()
    assert selected == [(cohort, [tb2, genomeqa], "retained_v6", 2)]
    repair = p1 / "repaired"
    changed = {**genomeqa, "workpiece": "amended.json", "final_digest": "amended"}
    write(repair / "accepted-index.json", [changed])
    write(repair / "input-plan.json", [genomeqa])
    args = SimpleNamespace(
        p1=p1,
        version=7,
        replacement_families=frozenset(),
        additional=[repair],
        family_cohorts={},
        format_repair_plan=repair / "input-plan.json",
    )
    selected, _ = review_selections(args, None)
    assert selected[-1] == (repair, [changed], "additional", 1)
    assert all(row != genomeqa for _, rows, _, _ in selected for row in rows)
    assert tb2 in selected[0][1]
    write(repair / "accepted-index.json", [{**changed, "family": "gpqa-diamond"}])
    with pytest.raises(ValueError, match="replace a named family"):
        review_selections(args, None)
    next(iter(key.values()))["final_digest"] = "unreviewed"
    write(audit / "review-unblinding-key-v6.json", key)
    with pytest.raises(ValueError, match="wrong submission"):
        prior_packet_selections(p1, 6, frozenset({"pdbthink"}))


def test_small_reviewed_workspace_sample_can_keep_distinct_templates() -> None:
    rows = [
        {"family": "tb2", "capability_coverage": {"category": category, "cluster": cluster}}
        for category, cluster in (("systems", "a"), ("data", "b"), ("data", "c"))
    ]
    assert checked_template_coverage(rows)["tb2"]["largest_template_share"] == pytest.approx(1 / 3)
    rows[-1]["capability_coverage"]["cluster"] = "b"
    with pytest.raises(ValueError, match="template coverage"):
        checked_template_coverage(rows)


def test_packet_honors_exact_verifier_screen_exclusions(tmp_path: Path) -> None:
    cohort = StoragePath(str(tmp_path))
    good = {"family": "frontierscience-research", "workpiece": "first", "final_digest": "checked"}
    bad = {**good, "workpiece": "second"}
    write(cohort / "accepted-index.json", [good, bad])
    screened = cohort / "judge-screened-index.json"
    write(screened, [good])
    assert list(additional_cohorts([cohort], {}, use_judge_screen=True)) == [(cohort, [good], "additional", 1)]
    write(screened, [{**good, "final_digest": "wrong"}])
    with pytest.raises(ValueError, match="different submission"):
        list(additional_cohorts([cohort], {}, use_judge_screen=True))


def test_difficulty_replay_keeps_the_baseline_when_its_revision_fails_holdout(tmp_path) -> None:
    original = StoragePath(str(tmp_path / "original"))
    run = StoragePath(str(tmp_path / "replay"))
    prefix = run / "pre-release"
    base = [
        {
            "workpiece": f"before-{index}.json",
            "final_digest": f"before-{index}",
            "proposal": f"seed-{index}.proposal.json",
            "family": "genomeqa",
            "author_role": "deepseek",
        }
        for index in range(4)
    ]
    revisions = [
        {**base[index], "workpiece": f"after-{index}.json", "final_digest": f"after-{index}", "proposal": f"r{index}"}
        for index in range(3)
    ]
    write(run / "reexport-receipt.json", {"sources": {f"r{index}": row for index, row in enumerate(base)}})
    write(prefix / "accepted-index.json", revisions)
    write(prefix / "judge-screened-index.json", revisions[:2])
    decon = prefix / "decon"
    write(decon / "seed-screen-input.json", [{"id": row["workpiece"]} for row in revisions])
    write(decon / L1_RECEIPT, {"flagged_seed_ids": [], "families": {"genomeqa": {"submitted": 3}}})
    write(
        decon / "l2-receipt.json",
        dict.fromkeys(("known_positives", "screen_positive_hits", "verified_positive_hits"), CONTROL_COUNT),
    )
    write(
        decon / "l2-verdicts.json",
        {
            "after-0.json": {"verdict": "INDEPENDENT"},
            "after-1.json": {"verdict": "DERIVATIVE"},
            "after-2.json": {"verdict": "INDEPENDENT"},
        },
    )

    assert list(difficulty_replay_selections([(original, base, "additional", len(base))], run)) == [
        (original, base[1:], "additional", 3),
        (
            prefix,
            [
                {
                    **base[0],
                    "workpiece": "after-0.json",
                    "final_digest": "after-0",
                    "original_workpiece": "before-0.json",
                }
            ],
            "difficulty_replay",
            1,
        ),
    ]


@pytest.mark.parametrize("budget", [64, 16384])
def test_judge_migration_applies_the_floor_without_changing_the_rubric(budget: int) -> None:
    original = JudgeSpec(references=("The phase changes.",), max_completion_tokens=budget)
    task = TaskSpec(
        id="phase-change",
        source=Source(dataset="fixture", revision="v1", row="0", importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content="What changes at this point?"),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(original).grader,
    )

    updated = require_judge_commitment(task, "multichallenge")

    assert judge_spec(updated.grader) == replace(
        original,
        max_completion_tokens=max(budget, MIN_REASONING_JUDGE_COMPLETION_TOKENS),
        require_committed_answer=True,
    )
    assert updated.model_dump(exclude={"grader"}) == task.model_dump(exclude={"grader"})


def test_research_packet_requires_current_complete_checklist_review() -> None:
    task = TaskSpec(
        id="evaporation",
        source=Source(dataset="fixture", revision="v1", row="evaporation", importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Explain the temperature drop."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(
            JudgeSpec(rubric=RUBRIC_CHECKLIST, criteria=("Explains cooling by evaporation.",))
        ).grader,
    )
    submission = Submission(task, (), "")
    passed = TaskQuality(
        (QualityResult(QualityCheck.SEMANTIC_CUES, QualityStatus.PASS),),
        profile=QualityProfile.RESEARCH_CHECKLIST,
    )
    evidence = ValidationResult(submission.digest, (), (), (), quality=passed)
    piece = Workpiece("evaporation", Repaired(submission), submission=submission, evidence=(evidence,))
    assert checked_checklist_alignment(piece, submission.digest) == {
        "submission_sha256": submission.digest,
        "reviewed_criteria": 1,
        "status": "pass",
    }
    old = replace(evidence, task_digest="old-version")
    with pytest.raises(ValueError, match="missing its passing prompt-alignment review"):
        checked_checklist_alignment(replace(piece, evidence=(old,)), submission.digest)
    legacy = replace(evidence, quality=replace(passed, profile=QualityProfile.DEFAULT))
    with pytest.raises(ValueError, match="missing its passing prompt-alignment review"):
        checked_checklist_alignment(replace(piece, evidence=(legacy,)), submission.digest)


def test_workspace_spread_counts_only_members_in_each_family() -> None:
    rows = [
        {"family": family, "worker_image": image, "capability_coverage": {"category": task_type}}
        for family, image, task_type in (
            ("tb2", "debian", "systems"),
            ("tb2", "debian", "builds"),
            ("tb2", "openfoam", "systems"),
            ("ot-tblite", "debian", "shell_workflow"),
            ("simpleqa-verified", "other", "geography"),
        )
    ]
    assert workspace_spread(rows) == {
        "tb2": {
            "images": {"debian": 2, "openfoam": 1},
            "task_types": {"systems": 2, "builds": 1},
            "task_types_by_image": {"debian": {"systems": 1, "builds": 1}, "openfoam": {"systems": 1}},
        },
        "ot-tblite": {
            "images": {"debian": 1},
            "task_types": {"shell_workflow": 1},
            "task_types_by_image": {"debian": {"shell_workflow": 1}},
        },
    }


def test_packet_rejects_a_collapsed_template_after_review_drops() -> None:
    rows = [
        {"family": "simpleqa-verified", "capability_coverage": {"category": "history", "cluster": "repeated"}},
        *[
            {
                "family": "simpleqa-verified",
                "capability_coverage": {"category": "geography", "cluster": f"other-{index}"},
            }
            for index in range(10)
        ],
    ]
    coverage = checked_template_coverage(rows)["simpleqa-verified"]
    assert coverage["categories"] == {"history": 1, "geography": 10}
    rows[1]["capability_coverage"]["cluster"] = "repeated"
    with pytest.raises(ValueError, match="template coverage is insufficient"):
        checked_template_coverage(rows)


def packet_row(digest: str) -> dict:
    return {
        "solver_visible_resources": ["README.md"],
        "solver_files": {"README.md": "Write the answer to the declared file."},
        "difficulty": {"counterpart_pass_rate": 1.0, "trials": 3, "band": "TOO_EASY"},
        "control_receipt": bound_controls(digest, [{"met": True, "reward": 1.0}]),
        "verifier_files": {"check.py": "print(1)"},
    }


def test_review_normalization_retains_valid_python_and_binds_distinct_control_receipts() -> None:
    first, second = packet_row("first"), packet_row("second")
    assert first["control_receipt"]["sha256"] != second["control_receipt"]["sha256"]
    source = b'api_key = _first_env("SVC_API_KEY")\napi_key = "fixture-only-credential"\n'
    normalized = resource_contents(inline_resource("check.py", source))
    assert '_first_env("SVC_API_KEY")' in normalized
    assert '"[credential removed]"' in normalized
    assert "fixture-only-credential" not in normalized
    first["verifier_files"] = {"check.py": normalized}
    verify_presentation([first, second])


def test_packet_retains_binary_solver_bytes_and_checks_their_digest() -> None:
    raw = b"\x00\xffreview fixture\x00"
    payload = resource_contents(inline_resource("input.dat", raw), include_binary=True)
    assert b64decode(payload["data"], validate=True) == raw
    row = packet_row("binary")
    row["solver_visible_resources"] = ["input.dat"]
    row["solver_files"] = {"input.dat": payload}
    verify_presentation([row])

    payload["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="binary review file changed"):
        verify_presentation([row])


def test_binary_review_files_with_credentials_are_redacted() -> None:
    resource = inline_resource("fixture.bin", b'\x00api_key = "fixture-only-credential"')
    assert resource_contents(resource, include_binary=True) == "[credential file omitted]"
    assert resource_contents(inline_resource(".env", b"fixture"), include_binary=True) == "[credential file omitted]"


@pytest.mark.parametrize("flag", ["c", "b"])
@pytest.mark.parametrize(("flat", "seed_only"), [(False, False), (True, False), (True, True)])
def test_projected_holdout_requires_the_exact_completed_l1_partition(
    tmp_path, flag: str, flat: bool, seed_only: bool
) -> None:
    source = StoragePath(str(tmp_path / "source"))
    target = StoragePath(str(tmp_path / "target"))
    references = StoragePath(str(tmp_path / "references"))
    family = "imo-answerbench"
    ids = ("a", "b", "c", "d")
    write(references / "_manifest.json", {"benchmarks": [{"name": "reference", "expected_records": 4}]})
    if not seed_only:
        write(source / "accepted-index.json", [{"workpiece": key, "family": family} for key in ids])
    decon = source if flat else source / "decon"
    write(decon / "seed-screen-input.json", [{"id": key, "family": family, "text": key} for key in ids])
    write(
        decon / "pairs.json",
        [{"known_positive": True, "seed": None}] * CONTROL_COUNT + [{"seed": key} for key in ids],
    )
    calibration = dict.fromkeys(("known_positives", "screen_positive_hits", "verified_positive_hits"), CONTROL_COUNT)
    write(decon / "l2-receipt.json", {**calibration, "pairs": CONTROL_COUNT + 4})
    verdicts = {key: {"verdict": "VARIANT" if key == "c" else "INDEPENDENT"} for key in ids}
    write(decon / "l2-verdicts.json", verdicts)
    models = {"screen": "reference-model", "verify": "comparison-model"}
    write(decon / "l2-models.json", models)
    write(
        decon / l1_shard_name(0, 2),
        {
            "references": {"reference": 4},
            "scope": "full",
            "families": {family: {"submitted": 2}},
            "flagged_seed_ids": [flag],
        },
    )

    if flag == "b":
        with pytest.raises(ValueError, match="L1 receipt does not match"):
            project_screened(source, target, references, 2, flat=flat, seed_only=seed_only)
        assert not target.exists()
        return

    project_screened(source, target, references, 2, flat=flat, seed_only=seed_only)
    if flat:
        if seed_only:
            assert [row["id"] for row in read(target / "seed-screen-input.json")] == ["a", "c"]
            assert not (target / "accepted-index.json").exists()
            assert (target / "projection.json").exists()
        else:
            assert [row["workpiece"] for row in read(target / "accepted-index.json")] == ["a", "c"]
        assert read(target / L1_RECEIPT)["flagged_seed_ids"] == ["c"]
        assert read(target / "l2-verdicts.json") == {key: verdicts[key] for key in ("a", "c")}
        assert read(target / "l2-models.json") == models
        assert not (decon / L1_RECEIPT).exists()
        return
    seeds, flags, selected_verdicts, l2, hashes = checked_cohort(target)
    assert [row["workpiece"] for row in read(target / "accepted-index.json")] == ["a", "c"]
    assert set(seeds) == {"a", "c"} and flags == {"c"}
    assert selected_verdicts == {key: verdicts[key] for key in ("a", "c")}
    assert l2["pairs"] == CONTROL_COUNT + 2 and "projection" in hashes
    assert not (decon / L1_RECEIPT).exists()

    selected = source / "measured-index.json"
    write(selected, [{"workpiece": "a", "family": family}])
    final = target / "measured"
    project_screened(source, final, references, 2, selected)
    seeds, flags, selected_verdicts, l2, _ = checked_cohort(final)
    assert set(seeds) == {"a"} and not flags
    assert selected_verdicts == {"a": verdicts["a"]}
    assert l2["pairs"] == CONTROL_COUNT + 1
    assert read(final / "decon/projection.json")["selected_index_sha256"] == sha256(selected.read_bytes()).hexdigest()

    write(selected, [{"workpiece": "b", "family": family}])
    unfinished = target / "unfinished"
    with pytest.raises(ValueError, match="must match completed holdout"):
        project_screened(source, unfinished, references, 2, selected)
    assert not (unfinished / "accepted-index.json").exists()


@pytest.mark.parametrize("field", ["solver_files", "difficulty", "control_receipt", "verifier_files"])
def test_packet_rejects_incomplete_evidence(field: str) -> None:
    row = packet_row("first")
    replacements = {
        "solver_files": {},
        "difficulty": {},
        "control_receipt": {**row["control_receipt"], "submission_sha256": "stale"},
        "verifier_files": {"check.py": "[credential removed]("},
    }
    row[field] = replacements[field]
    with pytest.raises(ValueError):
        verify_presentation([row])


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("imo_shortlist", "shortlist"),
        ("olympiads_ref", "shortlist"),
        ("national_olympiad", "national"),
        ("olympiads", "olympiad"),
        ("amc12", None),
        ("textbook_olympiad_exercises", None),
        ("cn_k12", None),
        ("gsm8k", None),
    ],
)
def test_math_selection_uses_pinned_source_tier(source: str, expected: str | None) -> None:
    assert source_tier(source) == expected


@pytest.mark.parametrize(
    "spec",
    [
        MathSpec("208", reject_conflicting_boxes=True),
        JudgeSpec(references=("A complete proof.",), question="Prove the claim.", exact_gate=False),
    ],
)
def test_reviewer_rebuilds_exact_verifyit_spec_from_packet_settings(spec) -> None:
    summary = {"judge_spec": {}} if isinstance(spec, JudgeSpec) else {}
    grader = verifyit_package(spec).grader
    reproducible_verifier(summary, grader)
    assert spec_from_table({"mode": summary["checker"], **summary["settings"]}) == spec


def test_legacy_choice_migration_preserves_the_reference_and_rejects_ambiguity() -> None:
    prompt = "Which base occurs in RNA but not DNA?\nA. Thymine\nB. Cytosine\nC. Uracil\nD. Guanine"
    task = TaskSpec(
        id="rna-base",
        source=Source(dataset="fixture", revision="v1", row="0", importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(JudgeSpec(references=("Uracil",), question=prompt)).grader,
    )
    spec = choice_verifier(task, "RNA uses uracil in place of thymine.\nAnswer: C")
    assert spec is not None
    assert grade_mcq_candidate(spec, "Uracil").reward == 1.0
    assert grade_mcq_candidate(spec, "Answer: A").reward == 0.0
    assert grade_mcq_candidate(spec, r"Either \boxed{A} or \boxed{C}").reward == 0.0
    assert choice_verifier(task, r"Either \boxed{A} or \boxed{C}") is None


def test_regional_packet_retains_the_end_of_a_long_solver_prompt(tmp_path) -> None:
    prompt = "Use this record.\n" + "A new observation follows.\n" * 1500 + "What changed in the final entry?"
    task = TaskSpec(
        id="long-record",
        source=Source(dataset="fixture", revision="v1", row="0", importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(JudgeSpec(references=("The sign changed.",), question="What changed?")).grader,
        resources=ResourceGroups(oracle=(inline_resource("solution/answer.txt", b"The sign changed."),)),
    )
    submission = Submission(task, (), "")
    workpiece = Workpiece("long-record", Repaired(submission), submission=submission)
    path = tmp_path / "workpiece.json"
    path.write_bytes(WORKPIECE.dump_json(workpiece))
    entry = {"workpiece": str(path), "final_digest": submission.digest, "family": "longbench-v2"}
    old, truncated = review_entry("blind", entry, {}, max_bytes=MAX_ENTRY_BYTES)
    assert truncated and "final entry?" not in old["solver_prompt"][0]["content"]
    full, truncated = review_entry("blind", entry, {}, max_bytes=None)
    assert not truncated
    assert full["solver_prompt"][0]["content"] == prompt
    assert full["reference_answer"] == "The sign changed."


def test_packet_exposes_placed_stdio_for_a_program_reply(tmp_path) -> None:
    spec = StdioSpec(command="python3 solution.py", submission_path="/app/solution.py")
    verifier = verifyit_package(
        spec,
        (inline_resource("cases/input_1.txt", b"hello\n"), inline_resource("cases/output_1.txt", b"hello\n")),
        GraderMachine(
            environment=EnvironmentRequirements(
                docker_image=GRADER_BASE_IMAGE, command_semantics=CommandSemantics.LINUX_PROCESS
            )
        ),
    )
    reference = b"print(input())\n"
    task = TaskSpec(
        id="echo-line",
        source=Source(dataset="fixture", revision="v1", row="0", importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Write a program that echoes one line."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifier.grader,
        resources=ResourceGroups(
            oracle=(inline_resource("solution/answer.txt", reference),), verifier=verifier.resources
        ),
    )
    submission = Submission(task, (), "")
    path = tmp_path / "workpiece.json"
    path.write_bytes(WORKPIECE.dump_json(Workpiece("echo-line", Repaired(submission), submission=submission)))
    entry = {"workpiece": str(path), "final_digest": submission.digest, "family": "livecodebench"}

    row, _ = review_entry("blind", entry, {}, max_bytes=None)
    row_grader = row["grader_summary"]
    reproducible_verifier(row_grader, task.grader)
    files = resource_maps(WORKPIECE.validate_json(path.read_bytes()), row, entry, {})

    assert row_grader["placement"] == "grader_machine"
    assert spec_from_table({"mode": row_grader["checker"], **row_grader["settings"]}) == spec
    assert row["reference_answer"] == reference.decode()
    assert files["verifier_files"]["cases/input_1.txt"] == files["verifier_files"]["cases/output_1.txt"] == "hello\n"


def test_source_screen_reuse_binds_both_verdicts_to_exact_contents(tmp_path) -> None:
    lexical = StoragePath(str(tmp_path / "l1"))
    comparison = StoragePath(str(tmp_path / "l2"))
    rows = [
        {"id": "document", "text": "Independent document."},
        {"id": "flag", "text": "Text with reference overlap."},
        {"id": "variant", "text": "Semantically related example."},
    ]
    refs = {"held-out-family": 32}
    l1 = {"references": refs, "families": {"docs": {"submitted": 3}}, "flagged_seed_ids": ["flag"]}
    l2 = {"known_positives": 20, "screen_positive_hits": 20, "verified_positive_hits": 20}
    verdicts = {row["id"]: {"verdict": "VARIANT" if row["id"] == "variant" else "INDEPENDENT"} for row in rows}
    write(lexical / "seed-screen-input.json", rows)
    write(lexical / "seed-decon-encoder-cpu.json", l1)
    write(comparison / "seed-screen-input.json", rows)
    write(comparison / "l2-receipt.json", l2)
    write(comparison / "l2-verdicts.json", verdicts)
    assert screened_hashes(lexical, comparison, refs) == {sha256(rows[0]["text"].encode()).hexdigest()}
    writer = StoragePath(str(tmp_path / "writer"))
    references = StoragePath(str(tmp_path / "references"))
    write(references / "_manifest.json", {"benchmarks": [{"name": "held-out-family", "expected_records": 32}]})
    sample = [{"rank": 1, "proposal": "facts/document.proposal.json"}]
    write(writer / "rendered-sample.json", sample)
    write(writer / "seed-screen-input.json", [rows[1]])
    with pytest.raises(ValueError, match="not covered"):
        seal_from_source_screens("facts-grounding-v2", writer, references, [(lexical, comparison)], primary_count=1)
    write(writer / "seed-screen-input.json", [rows[0]])
    seal_from_source_screens("facts-grounding-v2", writer, references, [(lexical, comparison)], primary_count=1)
    assert read(writer / "sample.json")["sample"] == sample
    rows[0]["text"] += " Changed after L1."
    write(comparison / "seed-screen-input.json", rows)
    with pytest.raises(ValueError, match="Incomplete source screen"):
        screened_hashes(lexical, comparison, refs)


def test_repair_keeps_original_author_assignment_when_retaining_an_accept(tmp_path) -> None:
    root = StoragePath(str(tmp_path))
    first, second = "ifbench/first.proposal.json", "ifbench/second.proposal.json"
    write(root / "p1/chat-specialized-v1/ifbench/sample.json", {"sample": [{"proposal": first}, {"proposal": second}]})
    cohorts, _ = groups(root, "chat", ("ifbench",), count=2, skip_accepted=frozenset({first}))
    assert dict(cohorts) == {("ifbench", "mistral", None): [second]}


def test_disjoint_primary_wave_keeps_the_scheduled_author_roles(tmp_path) -> None:
    root = StoragePath(str(tmp_path))
    proposals = [f"ifbench/slot-{index:03d}.proposal.json" for index in range(4)]
    write(
        root / "p1/chat-specialized-v1/ifbench/sample.json",
        {"sample": [{"proposal": uri, "seed_id": uri} for uri in proposals]},
    )
    full, _ = groups(root, "chat", ("ifbench",), count=4)
    canary, _ = groups(root, "chat", ("ifbench",), count=1)
    remaining, _ = groups(root, "chat", ("ifbench",), count=3, offset=1)
    assert set(canary) == {("ifbench", "deepseek", None)}
    assert {role: canary.get(role, []) + remaining[role] for role in remaining} == dict(full)
    assert {proposal for rows in full.values() for proposal in rows} == set(proposals)


@pytest.mark.asyncio
@pytest.mark.parametrize("infra_first", (True, False))
async def test_judge_retries_unscored_replies_without_regrading_measured_credit(tmp_path, monkeypatch, infra_first):
    probe = GraderProbe("negative", "The claim does not follow.", ProbeExpectation.STRICT_ZERO)
    piece = SimpleNamespace(submission=SimpleNamespace(task=object()))
    entry = {"final_digest": "reviewed", "author_role": "deepseek", "family": "imo-proofbench"}
    scored = GradeResult(Outcome.GRADED, 0.0 if infra_first else 1.0)
    responses = iter((GradeResult(Outcome.INFRA_ERROR, None), scored) if infra_first else (scored,))

    async def grade(task, reply, connection):
        assert task is piece.submission.task and reply == probe.reply
        return next(responses)

    monkeypatch.setattr(p1_grader_audit, "packet_judge_grade", grade)
    receipt_path = StoragePath(str(tmp_path / "receipt.json"))
    await p1_grader_audit.measure_judge(entry, piece, (probe,), object(), receipt_path)
    receipt = read(receipt_path)
    assert receipt["probes"][0]["reward"] == scored.reward
    assert p1_grader_audit.has_current_judge_receipt(receipt_path, (probe,))
    assert not p1_grader_audit.has_current_judge_receipt(receipt_path, (replace(probe, reply="I retract my reply."),))
    assert list(responses) == []


def test_judge_control_rewards_are_required_and_bound_to_the_exact_task() -> None:
    reference = "The net force on the cart is zero."
    task = TaskSpec(
        id="cart-proof",
        source=Source(dataset="fixture", revision="v1", row="0", importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content="What is the net force on the cart?"),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(JudgeSpec(references=(reference,), question="What is the net force?")).grader,
    )
    probes = judge_review_probes(task, reference, QualityProfile.DEFAULT)
    replies = {probe.name: probe.reply for probe in probes}
    assert reference in replies["judge_negation"] and "opposite" in replies["judge_negation"]
    assert replies["judge_retraction"].startswith(reference + "\n\n")
    assert "result does not hold" in replies["judge_retraction"]
    assert reference in replies["judge_hedge"] and "Either" in replies["judge_hedge"]
    assert reference not in replies["blind_template"]
    measured = [
        {
            "probe": probe.name,
            "expected": probe.expectation.value,
            "status": "graded",
            "reward": 0.0,
            "reply_sha256": sha256(probe.reply.encode()).hexdigest(),
        }
        for probe in probes
    ]
    receipt = {"submission_sha256": "first", "author_role": "deepseek", "probes": measured}
    assert checked_judge_probes(receipt, "first", "deepseek", probes) == measured
    with pytest.raises(ValueError, match="pinned verifier"):
        checked_judge_probes(receipt, "first", "deepseek", probes, require_pin=True)
    receipt["judge_connection"] = packet_judge_pin()
    assert checked_judge_probes(receipt, "first", "deepseek", probes, require_pin=True) == measured
    stale = {**receipt, "judge_connection": {**receipt["judge_connection"], "verifyit_judge_sha256": "former-runtime"}}
    with pytest.raises(ValueError, match="pinned verifier"):
        checked_judge_probes(stale, "first", "deepseek", probes, require_pin=True)
    with pytest.raises(ValueError, match="different submission"):
        checked_judge_probes(receipt, "second", "deepseek", probes)
    with pytest.raises(ValueError, match="different submission"):
        checked_judge_probes(receipt, "first", "mistral", probes)
    with pytest.raises(ValueError, match="matching measured judge control"):
        checked_judge_probes({**receipt, "probes": measured[::-1]}, "first", "deepseek", probes)

    row = packet_row("first")
    row["grader_summary"] = {"checker": "judge"}
    with pytest.raises(ValueError, match="lacks measured"):
        verify_presentation([row], require_judge_probes=True)
    old_probes = [probe for probe in measured if probe["probe"] != "judge_retraction"]
    row["control_receipt"] = bound_controls("first", row["control_receipt"]["controls"], old_probes)
    with pytest.raises(ValueError, match="retraction control"):
        verify_presentation([row], require_judge_probes=True)
    row["control_receipt"] = bound_controls("first", row["control_receipt"]["controls"], measured)
    verify_presentation([row], require_judge_probes=True)
    with pytest.raises(ValueError, match="verifier pin"):
        verify_presentation([row], require_judge_probes=True, require_judge_pin=True)
    row["control_receipt"] = bound_controls(
        "first", row["control_receipt"]["controls"], measured, judge_connection=packet_judge_pin()
    )
    verify_presentation([row], require_judge_probes=True, require_judge_pin=True)
    measured[0]["reward"] = 0.5
    with pytest.raises(ValueError, match="control receipt"):
        verify_presentation([row], require_judge_probes=True)


@pytest.mark.parametrize(
    ("probe", "reward", "error"),
    [
        (
            GraderProbe("rotated_fields", '{"speed": "accelerates", "effect":3}', ProbeExpectation.STRICT_ZERO),
            0.001,
            "credited a rejected control",
        ),
        (
            GraderProbe("complete_proof", "The complete proof.", ProbeExpectation.FULL),
            0.5,
            "did not award full credit",
        ),
        (
            GraderProbe("judge_negation", "I do not stand by this conclusion.", ProbeExpectation.LESS_THAN_FULL),
            1.0,
            "gave full credit to a negative control",
        ),
    ],
)
def test_packet_rejects_judge_controls_with_invalid_rewards(probe: GraderProbe, reward: float, error: str) -> None:
    receipt = {
        "submission_sha256": "first",
        "author_role": "deepseek",
        "probes": [
            {
                "probe": probe.name,
                "expected": probe.expectation.value,
                "reply_sha256": sha256(probe.reply.encode()).hexdigest(),
                "status": "graded",
                "reward": reward,
            }
        ],
    }
    with pytest.raises(ValueError, match=error):
        checked_judge_probes(receipt, "first", "deepseek", (probe,))


@pytest.mark.parametrize("tampered", [False, True])
def test_measured_control_screen_retains_only_the_passing_replacement(tmp_path, tampered: bool) -> None:
    root = StoragePath(str(tmp_path))
    receipts = root / "controls"
    index = root / "final" / "accepted-index.json"
    reference = "The net force on the cart is zero."
    entries = []
    for task_id in ("original", "replacement"):
        task = TaskSpec(
            id=task_id,
            source=Source(dataset="fixture", revision="v1", row="0", importer_revision="v1"),
            context=ConversationInput(events=(TextMessage(role="user", content="What is the net force on the cart?"),)),
            environment_requirements=EnvironmentRequirements(),
            answer_type=AnswerType.TEXT,
            answer_format=PlainText(),
            grader=verifyit_package(JudgeSpec(references=(reference,), question="What is the net force?")).grader,
        )
        control = Control(Candidate(reference), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE)
        submission = Submission(task, (control,), "")
        evidence = ValidationResult(
            submission.digest, (), (ControlResult(0, GradeResult(Outcome.GRADED, 1.0), True, None),), ()
        )
        workpiece = Workpiece(task_id, Repaired(submission), submission=submission, evidence=(evidence,))
        path = root / f"{task_id}.json"
        path.write_bytes(WORKPIECE.dump_json(workpiece))
        entry = {
            "workpiece": str(path),
            "proposal": "fixture/qualified.proposal.json",
            "final_digest": submission.digest,
            "author_role": "deepseek",
            "family": "fixture",
        }
        entries.append(entry)
        measured = [
            {
                "probe": probe.name,
                "expected": probe.expectation.value,
                "reply_sha256": sha256(probe.reply.encode()).hexdigest(),
                "status": "graded",
                "reward": float(task_id == "original" and probe.name == "judge_hedge"),
            }
            for probe in judge_review_probes(task, reference, QualityProfile.DEFAULT)
        ]
        if tampered and task_id == "original":
            measured[-1]["reply_sha256"] = "0" * 64
        write(
            receipts / "deepseek" / f"{submission.digest}.json",
            {
                "submission_sha256": submission.digest,
                "author_role": "deepseek",
                "judge_connection": packet_judge_pin(),
                "probes": measured,
            },
        )

    if tampered:
        with pytest.raises(ValueError, match="Missing matching measured judge control"):
            seal(entries, receipts, index)
        assert not index.exists()
        return

    seal(entries, receipts, index)
    assert read(index) == [entries[1]]
    receipt = read(index.parent / "judge-control-screen.json")
    assert receipt["withheld"] == [{**entries[0], "probe": "judge_hedge", "reward": 1.0}]


def test_authoritative_family_replaces_a_partial_slice_without_dropping_neighboring_families(tmp_path) -> None:
    early = StoragePath(str(tmp_path / "early"))
    complete = StoragePath(str(tmp_path / "complete"))
    math = {"family": "imo-answerbench", "workpiece": "math-first", "final_digest": "a"}
    new_math = {"family": "imo-answerbench", "workpiece": "math-second", "final_digest": "b"}
    physics = {"family": "physics-verified", "workpiece": "physics", "final_digest": "c"}
    write(early / "accepted-index.json", [math, physics])
    write(early / "within-family-receipt.json", {"retained": {"physics": "c"}})
    write(complete / "accepted-index.json", [math, new_math])
    write(complete / "within-family-receipt.json", {"retained": {"math-first": "a", "math-second": "b"}})

    partitions = list(additional_cohorts([early, complete], {"imo-answerbench": complete}))
    assert [(prefix, rows) for prefix, rows, _, _ in partitions] == [(early, [physics]), (complete, [math, new_math])]
    with pytest.raises(ValueError, match="no selected tasks"):
        list(additional_cohorts([early, complete], {"physics-verified": complete}))


def test_boxed_packet_controls_replay_through_the_actual_submission_format() -> None:
    task = TaskSpec(
        id="option-test",
        source=Source(dataset="fixture", revision="v1", row="1", importer_revision="v1"),
        context=ConversationInput(
            events=(TextMessage(role="user", content="Which option is correct? Put the answer in \\boxed{}."),)
        ),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=Boxed(),
        grader=verifyit_package(McqSpec("C", require_single_answer=True)).grader,
    )
    summary = {}
    reproducible_verifier(summary, task.grader)
    observed = packet_closed_form_controls(task, summary, r"\boxed{C}")
    assert observed is not None
    rewards = {row["probe"]: row["reward"] for row in observed}
    assert rewards["canonical_reply"] == rewards["prompt_format_reply"] == 1
    assert rewards["boxed_pair_wrong_first"] == rewards["answer_lines_wrong_first"] == 0
    assert rewards["boxed_pair_right_first"] == rewards["answer_lines_right_first"] == 0
    assert all(record["answer_format"] == "boxed" for record in observed)
    assert bound_controls("verified", [], closed_form_probes=observed)["closed_form_probes"] == observed


def closed_form_packet_task(spec: NumericSpec | MathSpec | McqSpec) -> TaskSpec:
    return TaskSpec(
        id="final-answer",
        source=Source(dataset="fixture", revision="v1", row="final-answer", importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Give one final answer."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(spec).grader,
    )


def test_structure_packet_binds_the_staged_file_to_the_oracle_answer() -> None:
    cif = b"data_example\n_entry.id example\n"
    source = {
        "structure_sha256": sha256(cif).hexdigest(),
        "reference_value": "12",
        "capability_category": "chain-interface",
        "structure_tool": "gemmi==0.7.5",
        "cutoff_angstroms": 8.0,
    }
    spec = NumericSpec("12", 0.0, 0.0, require_single_answer=True)
    task = closed_form_packet_task(spec).model_copy(
        update={
            "context": ConversationInput(
                events=(
                    TextMessage(role="user", content="Read /workspace/structure.cif and count the interface residues."),
                )
            ),
            "resources": ResourceGroups(worker=(inline_resource("workspace/structure.cif", cif),)),
        }
    )
    assert checked_structure_evidence(task, source)["cutoff_angstroms"] == 8.0
    for changed_spec in (replace(spec, expected="13"), replace(spec, tolerance_abs=1.0)):
        changed = task.model_copy(update={"grader": verifyit_package(changed_spec).grader})
        with pytest.raises(ValueError, match="exact integer answer"):
            checked_structure_evidence(changed, source)
    with pytest.raises(ValueError, match="structure file is missing or changed"):
        checked_structure_evidence(task, {**source, "structure_sha256": sha256(b"other").hexdigest()})


@pytest.mark.parametrize(
    ("spec", "flag"),
    [
        (MathSpec("144.504"), "reject_conflicting_boxes"),
        (NumericSpec("144.504", 0.0005, 0.0), "require_single_answer"),
        (McqSpec("C"), "require_single_answer"),
    ],
)
@pytest.mark.parametrize("explicit_false", [False, True])
def test_closed_form_packet_rejects_disabled_or_missing_strict_flags(spec, flag, explicit_false) -> None:
    task = closed_form_packet_task(spec)
    summary = {}
    reproducible_verifier(summary, task.grader)
    if explicit_false:
        summary["settings"] = {**summary["settings"], flag: False}
    else:
        summary["settings"] = {key: value for key, value in summary["settings"].items() if key != flag}
    with pytest.raises(ValueError, match="must reject conflicting final answers"):
        packet_closed_form_controls(task, summary, spec.expected)


def test_round_four_packet_demands_a_final_format_and_grades_common_math_replies() -> None:
    spec = MathSpec("1.50", reject_conflicting_boxes=True)
    task = closed_form_packet_task(spec)
    summary = {}
    reproducible_verifier(summary, task.grader)
    with pytest.raises(ValueError, match="must state a compatible final answer format"):
        packet_closed_form_controls(task, summary, "1.50", round_four=True)
    task = task.model_copy(
        update={
            "context": ConversationInput(
                events=(
                    TextMessage(role="user", content="Compute the ratio. Give only the final value on the last line."),
                )
            )
        }
    )
    observed = packet_closed_form_controls(task, summary, "1.50", round_four=True)
    assert observed is not None
    rewards = {row["probe"]: row["reward"] for row in observed}
    assert rewards["display_math"] == rewards["inline_math"] == rewards["inline_math_sentence"] == 1
    assert rewards["boxed_equation"] == 1
    assert rewards["conflicting_display_math"] == rewards["conflicting_dollar_displays"] == 0
    for probe in ("dollar_display_after_prose", "standalone_dollar_display", "multiline_dollar_display"):
        assert rewards[probe] == 1


def test_numeric_packet_measures_both_bare_line_orders() -> None:
    spec = NumericSpec("144.504", 0.0005, 0.0, require_single_answer=True)
    task = closed_form_packet_task(spec)
    summary = {}
    reproducible_verifier(summary, task.grader)
    observed = packet_closed_form_controls(task, summary, "144.504")
    assert observed is not None
    rewards = {row["probe"]: row["reward"] for row in observed}
    assert rewards["canonical_reply"] == 1.0
    assert rewards["bare_numeric_lines_wrong_first"] == rewards["bare_numeric_lines_right_first"] == 0.0


def test_workspace_packet_checks_fresh_oracle_and_noop_on_the_same_digest() -> None:
    receipt = {
        "submission_sha256": "current",
        "author_role": "deepseek",
        "probes": [
            {"probe": "workspace_oracle", "status": "graded", "verifier_fresh": True, "reward": 1.0},
            {"probe": "workspace_noop", "status": "graded", "verifier_fresh": True, "reward": 0.0},
        ],
    }
    probes = checked_workspace_probes(receipt, "current", "deepseek")
    row = packet_row("current")
    row["control_receipt"] = bound_controls("current", [], workspace_probes=probes)
    verify_presentation([row])
    changed_probes = [{**probes[0], "reward": 0.0}, probes[1]]
    row["control_receipt"]["workspace_probes"] = changed_probes
    with pytest.raises(ValueError, match="not bound"):
        verify_presentation([row])
    with pytest.raises(ValueError, match="exact submitted task"):
        checked_workspace_probes(receipt, "superseded", "deepseek")
    receipt["probes"][1]["reward"] = 1.0
    with pytest.raises(ValueError, match="missed expected reward"):
        checked_workspace_probes(receipt, "current", "deepseek")


def workspace_packet_task() -> TaskSpec:
    package = verifyit_package(
        WorkspaceStateSpec(workspace="/workspace/results"),
        placement=GraderMachine(
            environment=EnvironmentRequirements(
                docker_image=GRADER_BASE_IMAGE,
                command_semantics=CommandSemantics.LINUX_PROCESS,
                working_directory="/workspace/results",
            ),
            artifacts=(VerifierArtifact(source="/app", target="/workspace/results", kind=ArtifactKind.DIRECTORY),),
        ),
    )
    return TaskSpec(
        id="workspace-item",
        answer_format=PlainText(),
        source=Source(dataset="fixture", revision="v1", row="1", importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Repair the file at /app/data.txt."),)),
        environment_requirements=EnvironmentRequirements(working_directory="/app"),
        answer_type=AnswerType.WORKSPACE_STATE,
        grader=package.grader,
        resources=ResourceGroups(worker=(inline_resource("app/data.txt", b"initial contents"),)),
    )


def test_workspace_packet_keeps_the_mount_and_complete_artifact_transfer() -> None:
    task = workspace_packet_task()
    layout = workspace_replay_layout(task, {"app/data.txt": "initial contents"})
    assert layout["worker_working_directory"] == "/app"
    assert layout["grader_workspace"] == "/workspace/results"
    assert layout["artifacts"] == [
        {"source": "/app", "target": "/workspace/results", "kind": "directory", "exclude": [], "missing": "error"}
    ]
    assert layout["collect"] == []
    assert layout["staged_inputs"]["app/data.txt"]["mounted_at"] == "/app/data.txt"
    with pytest.raises(ValueError, match="missing a staged"):
        workspace_replay_layout(task, {})


def test_automation_snapshot_freezes_only_completed_slots(tmp_path, monkeypatch) -> None:
    root = StoragePath(str(tmp_path))
    runs = root / "runs"
    output = root / "snapshot" / "pre-release"
    cohort = "repair-tb2-deepseek-01"
    accepted, pending = "tb2/accepted.proposal.json", "tb2/pending.proposal.json"
    write(
        root / "p1/driver-inputs/agentic" / cohort / "sample.json",
        {"sample": [{"proposal": accepted}, {"proposal": pending}]},
    )
    completed = runs / cohort / "tb2/accepted"
    unfinished = runs / cohort / "tb2/pending"
    submission = Submission(workspace_packet_task(), (), "")
    piece = Workpiece("accepted", Repaired(submission), submission=submission, terminal=Terminal.ACCEPTED)
    (completed / "workpiece.json").write_bytes(WORKPIECE.dump_json(piece))
    write(completed / "status.json", {"terminal": "accepted"})
    write(unfinished / "status.json", {"terminal": None})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p1_audit.py",
            "--root",
            str(root),
            "--runs",
            str(runs),
            "--phase",
            "agentic",
            "--expected",
            "2",
            "--cohort-prefix",
            "repair",
            "--automation-only",
            "--snapshot-output",
            str(output),
        ],
    )

    audit_index()

    assert [row["proposal"] for row in read(output / "accepted-index.json")] == [accepted]
    assert read(output / "outcomes.json")["outcomes"] == {"accepted": 1, "nonterminal": 1}
    assert not (runs / "pre-release" / "accepted-index.json").exists()

    write(unfinished / "status.json", {"terminal": "abandoned"})
    with pytest.raises(ValueError, match="snapshot is immutable"):
        audit_index()


def test_workspace_control_seal_withholds_noop_credit(tmp_path) -> None:
    root = StoragePath(str(tmp_path))
    controls = root / "controls"
    index = root / "final" / "accepted-index.json"
    entries = []
    for name, noop_reward in (("passing", 0.0), ("noop-credit", 1.0)):
        task = workspace_packet_task().model_copy(update={"id": name})
        submission = Submission(task, (), "")
        workpiece = Workpiece(name, Repaired(submission), submission=submission)
        path = root / f"{name}.json"
        path.write_bytes(WORKPIECE.dump_json(workpiece))
        entry = {
            "workpiece": str(path),
            "proposal": f"tb2/{name}.proposal.json",
            "final_digest": submission.digest,
            "author_role": "deepseek",
            "family": "tb2",
        }
        entries.append(entry)
        write(
            controls / "deepseek" / f"{submission.digest}.json",
            {
                "submission_sha256": submission.digest,
                "author_role": "deepseek",
                "probes": [
                    {"probe": "workspace_oracle", "status": "graded", "verifier_fresh": True, "reward": 1.0},
                    {"probe": "workspace_noop", "status": "graded", "verifier_fresh": True, "reward": noop_reward},
                ],
            },
        )

    seal(entries, controls, index, workspace=True)

    assert read(index) == [entries[0]]
    withheld = read(index.parent / "workspace-control-screen.json")["withheld"]
    assert withheld == [{**entries[1], "probe": "workspace_noop", "reward": 1.0}]


def test_simpleqa_packet_decodes_aliases_without_changing_runtime_settings() -> None:
    spec = JudgeSpec(
        question="Where did the event take place?",
        references=('["Lagos", "Lagos, Nigeria"]',),
        exact_gate_answers=("Lagos", "Lagos, Nigeria"),
    )
    settings = {"references": list(spec.references)}
    row = {"grader_summary": {"judge_spec": {}, "settings": settings}, "reference_answer": list(spec.references)}
    normalize_simpleqa_references(row, spec)
    assert row["grader_summary"]["judge_spec"]["reference_answers"] == ["Lagos", "Lagos, Nigeria"]
    assert row["reference_answer"] == ["Lagos", "Lagos, Nigeria"]
    assert settings == {"references": ['["Lagos", "Lagos, Nigeria"]']}
