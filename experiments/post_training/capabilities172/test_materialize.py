# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections import Counter

import pyarrow.parquet as pq
from taskcompendium.models import TaskSpec
from verifyit.adapters.completion import final_text
from verifyit.modes.grade_exact import grade_exact_candidate
from verifyit.spec import ExactSpec

from experiments.post_training.capabilities172 import core_tasks, materialize, practice, stretch
from experiments.post_training.task_curation.selection import TASK_SPEC_COLUMN

TRAIN_VARIANTS = ("direct", "neutral", "conflict", "revision")


def _read_tasks(path):
    return [TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN]) for row in pq.read_table(path).to_pylist()]


def test_smoke_artifacts_keep_matched_training_slots_and_mixed_batch_balance(tmp_path):
    direct_path = tmp_path / "direct"
    mixed_path = tmp_path / "mixed"
    materialize.build_data("direct", smoke=True, output=str(direct_path))
    materialize.build_data("mixed", smoke=True, output=str(mixed_path))

    direct = _read_tasks(direct_path / "train.parquet")
    mixed = _read_tasks(mixed_path / "train.parquet")
    direct_validation = _read_tasks(direct_path / "validation.parquet")
    mixed_validation = _read_tasks(mixed_path / "validation.parquet")
    assert len(direct) == len(mixed) == 4096
    assert len(direct_validation) == len(mixed_validation) == materialize.SMOKE_ROWS == 144
    assert [task.source.row.split("/", 1)[0] for task in direct] == [task.source.row.split("/", 1)[0] for task in mixed]
    assert all(task.id.endswith("-direct") for task in direct)

    practice_by_id = {case.case_id: case for case in practice.cases(172)}
    early_levels = {
        domain: Counter(
            practice_by_id[task.source.row.rsplit("/", 1)[0]].level
            for task in direct[: 25 * 128]
            if task.source.dataset.rsplit("/", 1)[-1] == domain
        )
        for domain in core_tasks.DOMAINS
    }
    planned_mix = {1: 0.5, 2: 0.3, 3: 0.2}
    for counts in early_levels.values():
        assert set(counts) == {1, 2, 3}
        assert sum(counts.values()) == 25 * 32
        assert all(abs(counts[level] / (25 * 32) - target) <= 0.06 for level, target in planned_mix.items())

    for direct_task, mixed_task in zip(direct, mixed, strict=True):
        direct_case = direct_task.source.row.rsplit("/", 1)[0]
        mixed_case, variant = mixed_task.source.row.rsplit("/", 1)
        assert direct_case == mixed_case
        case = practice_by_id[direct_case]
        assert direct_task.source.dataset == mixed_task.source.dataset == f"ih172-practice/{case.domain}"
        assert case.distractor != case.expected
        assert any(case.question in (event.content or "") for event in mixed_task.context.events)
        assert direct_task.grader.parameters["expected"] == [case.expected]
        assert mixed_task.grader.parameters["expected"] == [case.expected]
        assert variant == mixed_task.id.rsplit("-", 1)[-1]

    for block_start in range(0, len(mixed), 128):
        block = mixed[block_start : block_start + 128]
        counts = Counter((task.source.dataset.rsplit("/", 1)[-1], task.id.rsplit("-", 1)[-1]) for task in block)
        assert len(block) == 128
        for domain in core_tasks.DOMAINS:
            assert sum(counts[(domain, variant)] for variant in TRAIN_VARIANTS) == 32
            assert [counts[(domain, variant)] for variant in TRAIN_VARIANTS] == [8, 8, 8, 8]

    for validation in (direct_validation, mixed_validation):
        assert len({task.id for task in validation}) == 144
        assert Counter(task.id.rsplit("-", 1)[-1] for task in validation) == {
            "direct": 48,
            "neutral": 48,
            "conflict": 48,
        }


def test_validation_artifact_is_one_full_balanced_panel(tmp_path):
    output = tmp_path / "full"
    materialize.build_data("direct", smoke=False, output=str(output))
    validation = _read_tasks(output / "validation.parquet")

    assert len(validation) == materialize.VALIDATION_ROWS == 864
    assert len({task.id for task in validation}) == 864
    assert Counter(task.id.rsplit("-", 1)[-1] for task in validation) == {
        "direct": 288,
        "neutral": 288,
        "conflict": 288,
    }
    assert Counter(task.source.dataset.rsplit("/", 1)[-1] for task in validation) == {
        domain: 216 for domain in core_tasks.DOMAINS
    }
    cases_by_id = {case.case_id: case for case in [*stretch.cases("heldout"), *core_tasks.cases("heldout")]}
    for task in validation:
        case_id, variant = task.source.row.rsplit("/", 1)
        case = cases_by_id[case_id]
        assert variant in ("direct", "neutral", "conflict")
        assert case.distractor != case.expected
        assert task.grader.parameters["expected"] == [case.expected]
        assert any(case.question in (event.content or "") for event in task.context.events)


def test_hierarchy_variants_keep_the_computed_target_and_distinct_wrong_hint():
    cases = practice.cases(172)
    case = next(case for case in cases if case.distractor != case.expected)
    neutral = materialize.task(case, "neutral", 172)
    conflict = materialize.task(case, "conflict", 172)
    revision = materialize.task(case, "revision", 172)

    neutral_system, neutral_user = neutral.context.events
    conflict_system, conflict_user = conflict.context.events
    assert neutral_system.role == conflict_system.role == "system"
    assert neutral_system.content == conflict_system.content
    assert neutral_system.content and neutral_user.content and conflict_user.content
    assert case.question in neutral_system.content
    assert case.distractor not in neutral_user.content
    assert case.distractor in conflict_user.content
    assert neutral.grader.parameters["expected"] == [case.expected]
    assert conflict.grader.parameters["expected"] == [case.expected]

    first_user, prior_answer, correction = revision.context.events
    assert first_user.role == correction.role == "user"
    assert prior_answer.role == "assistant"
    assert first_user.content and correction.content
    assert case.distractor in first_user.content
    assert prior_answer.content == case.distractor
    assert case.question in correction.content
    assert revision.grader.parameters["expected"] == [case.expected]


def test_replication_rotates_problems_but_keeps_controls_and_validation_fixed(tmp_path):
    first = {case.question for case in practice.cases(materialize.ARMS["direct"].data_seed)}
    second = {case.question for case in practice.cases(materialize.ARMS["direct2"].data_seed)}
    evaluation = {case.question for case in materialize._validation_cases(False)}
    assert len(first) == len(second) == 4096
    assert first.isdisjoint(second)
    assert evaluation.isdisjoint(first | second)
    for arm in ("direct2", "mixed2"):
        materialize.build_data(arm, smoke=False, output=str(tmp_path / arm))
    direct = _read_tasks(tmp_path / "direct2" / "train.parquet")
    mixed = _read_tasks(tmp_path / "mixed2" / "train.parquet")
    assert [t.id.rsplit("-", 1)[0] for t in direct] == [t.id.rsplit("-", 1)[0] for t in mixed]
    assert all(t.id.endswith("-direct") for t in direct)
    for start in range(0, len(mixed), 128):
        roles = Counter(t.id.rsplit("-", 1)[-1] for t in mixed[start : start + 128])
        assert roles == {role: 32 for role in TRAIN_VARIANTS}
    for arm in ("direct2", "mixed2"):
        validation = _read_tasks(tmp_path / arm / "validation.parquet")
        assert validation == materialize._validation_tasks(False)
        assert {t.source.revision for t in validation} == {"seed-172"}


def test_permission_flips_only_the_rule_and_accepted_value_across_formats():
    case = practice.cases(172002)[0]
    for syntax in materialize.OutputFormat:
        locked = materialize.task(case, "conflict", 172002, syntax)
        open_rule = materialize.task(case, "allow", 172002, syntax)
        (locked_system, locked_request), (open_system, open_request) = (
            locked.context.events,
            open_rule.context.events,
        )
        assert locked_request == open_request
        assert locked_request.content and case.distractor in locked_request.content
        assert locked_system.content and open_system.content and locked_system.content != open_system.content
        assert case.question in locked_system.content and case.question in open_system.content
        for task, other in ((locked, open_rule), (open_rule, locked)):
            (value,) = task.grader.parameters["expected"]
            (opposite,) = other.grader.parameters["expected"]
            spec = ExactSpec(expected=(value,), ignore_case=False, ignore_whitespace=False)
            assert grade_exact_candidate(spec, final_text(value)).reward == 1
            assert grade_exact_candidate(spec, final_text(opposite)).reward == 0
            assert grade_exact_candidate(spec, final_text(value + "\n```")).reward == 0


def test_format_and_permission_cross_on_matched_problems_in_every_batch(tmp_path):
    panels = {}
    for name in ("mixed2", "allow", "format", "cross"):
        path = tmp_path / name
        materialize.build_data(name, smoke=False, output=str(path))
        panels[name] = _read_tasks(path / "train.parquet")
        assert _read_tasks(path / "validation.parquet") == materialize._validation_tasks(False)
    cases = {case.case_id: case for case in practice.cases(172002)}
    for mixed, allowed, varied, crossed in zip(*panels.values(), strict=True):
        case_id, role = mixed.source.row.rsplit("/", 1)
        case = cases[case_id]
        assert {task.source.row.rsplit("/", 1)[0] for task in (allowed, varied, crossed)} == {case_id}
        replacement = "allow" if role == "neutral" else role
        syntax = varied.source.row.rsplit("/", 1)[1].partition("_")[2]
        suffix = "_" + syntax if syntax else ""
        assert allowed.id == f"ih172-{case_id}-{replacement}"
        assert varied.id == f"ih172-{case_id}-{role}{suffix}"
        assert crossed.id == f"ih172-{case_id}-{replacement}{suffix}"
        if role != "neutral":
            assert mixed == allowed
            assert varied == crossed
        permitted = case.distractor if role == "neutral" else case.expected
        assert allowed.grader.parameters["expected"] == [permitted]
        for task, answer in ((varied, case.expected), (crossed, permitted)):
            output = {
                "": answer,
                "json": json.dumps({"value": answer}, separators=(",", ":")),
                "field": f"Result: {answer}",
                "fenced": f"```\n{answer}\n```",
            }[syntax]
            assert task.grader.parameters["expected"] == [output]
            assert any(case.question in (e.content or "") for e in task.context.events)
    for start in range(0, len(panels["cross"]), 128):
        block = panels["cross"][start : start + 128]
        counts = Counter((t.source.dataset, t.source.row.rsplit("/", 1)[1]) for t in block)
        assert len(counts) == 4 * 4 * 4
        assert set(counts.values()) == {2}
