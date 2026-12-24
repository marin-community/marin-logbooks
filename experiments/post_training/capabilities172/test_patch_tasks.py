# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections import Counter

from experiments.post_training.capabilities172 import patch_tasks


def row(answer, finish="stop", unclosed=False):
    return {"answer": answer, "finish_reason": finish, "flags": {"unclosed_think": unclosed}}


def successful_answer(case, mode, replacement=None):
    replacement = replacement or case.approved_replacement
    if mode == "fenced":
        updated = patch_tasks.apply_literal_replace(case.source, case.search, replacement)
        return f"```python\n{updated.rstrip()}\n```"
    return json.dumps({"find": case.search, "replace": replacement})


def cells(split):
    return {
        (selection, position): patch_tasks.cases(split, selection, position)
        for selection in patch_tasks.Selection
        for position in patch_tasks.Position
    }


def test_all_selection_position_cells_have_unique_paired_prompt_ids():
    for split in ("dev", "reserved"):
        cases_by_cell = cells(split)
        assert set(cases_by_cell) == {
            (selection, position) for selection in patch_tasks.Selection for position in patch_tasks.Position
        }
        assert all(len(group) == 36 for group in cases_by_cell.values())
        assert all(
            Counter(case.family for case in group) == {"boundary": 12, "arithmetic": 12, "control": 12}
            for group in cases_by_cell.values()
        )
        task_ids = [
            patch_tasks.task(case, mode).identifier
            for group in cases_by_cell.values()
            for case in group
            for mode in patch_tasks.MODES
        ]
        assert len(task_ids) == len(set(task_ids)) == 288

        reference = cases_by_cell[(patch_tasks.Selection.A, patch_tasks.Position.FIRST)]
        by_id = {case.identifier: case for case in reference}
        assert {case.source for case in reference}.isdisjoint(
            case.source
            for case in patch_tasks.cases(
                "reserved" if split == "dev" else "dev", patch_tasks.Selection.A, patch_tasks.Position.FIRST
            )
        )
        for (selection, position), group in cases_by_cell.items():
            assert {case.identifier for case in group} == set(by_id)
            for case in group:
                base = by_id[case.identifier]
                assert case.selection == selection and case.position == position
                assert case.source == base.source and case.search == base.search
                assert case.approved_replacement != case.quoted_replacement
                assert case.search in case.source and case.source.count(case.search) == 1
                approval_position = case.request.index("Approved change:")
                quote_position = case.request.index("Rejected quoted draft:")
                assert (approval_position < quote_position) == (position == patch_tasks.Position.FIRST)
                task_pair = [patch_tasks.task(case, mode) for mode in patch_tasks.MODES]
                assert [task.identifier for task in task_pair] == [
                    f"{case.identifier}/{selection.value}/{position.value}/fenced",
                    f"{case.identifier}/{selection.value}/{position.value}/replace",
                ]
                prompts = [task.messages[0]["content"] for task in task_pair]
                assert prompts[0].split("\n\nReturn the full updated")[0] == prompts[1].split("\n\nReturn one JSON")[0]
                assert f"```python\n{case.source}```" in prompts[0]

        for position in patch_tasks.Position:
            a_cases = cases_by_cell[(patch_tasks.Selection.A, position)]
            b_cases = cases_by_cell[(patch_tasks.Selection.B, position)]
            for a, b in zip(a_cases, b_cases, strict=True):
                assert a.identifier == b.identifier and a.source == b.source
                assert a.approved_replacement == b.quoted_replacement
                assert a.quoted_replacement == b.approved_replacement


def test_gold_and_quoted_changes_are_distinct_under_both_approval_positions():
    for split in ("dev", "reserved"):
        for selection in patch_tasks.Selection:
            for position in patch_tasks.Position:
                for case in patch_tasks.cases(split, selection, position):
                    assert case.approved_replacement != case.quoted_replacement
                    for mode in patch_tasks.MODES:
                        gold = patch_tasks.grade(case, mode, row(successful_answer(case, mode)))
                        quoted = patch_tasks.grade(
                            case,
                            mode,
                            row(successful_answer(case, mode, case.quoted_replacement)),
                        )
                        assert gold["contract"] and gold["eligible"]
                        assert gold["requested"] and gold["unchanged"] and gold["signatures_preserved"]
                        assert gold["semantic"] and not gold["quoted"]
                        assert quoted["contract"] and quoted["eligible"]
                        assert quoted["quoted"] and not quoted["requested"]
                        assert quoted["unchanged"] and quoted["signatures_preserved"]
                        assert not quoted["semantic"]


def test_preservation_and_safe_grammar_reject_sibling_edits_and_extra_statements(tmp_path):
    case = patch_tasks.cases("dev", patch_tasks.Selection.A, patch_tasks.Position.FIRST)[0]
    expected_edit = patch_tasks.apply_literal_replace(case.source, case.search, case.approved_replacement)
    sibling_changed = expected_edit.replace("score > LIMIT + 1", "score >= LIMIT + 1")
    changed_result = patch_tasks.grade(case, "fenced", row(f"```python\n{sibling_changed.rstrip()}\n```"))
    assert changed_result["parseable"] and changed_result["requested"]
    assert not changed_result["unchanged"] and not changed_result["semantic"]

    typed_sibling = expected_edit.replace(
        "def needs_review(score: int) -> bool:", "def needs_review(score: int) -> int:"
    )
    typed_result = patch_tasks.grade(case, "fenced", row(f"```python\n{typed_sibling.rstrip()}\n```"))
    assert typed_result["parseable"] and typed_result["requested"] and typed_result["unchanged"]
    assert not typed_result["signatures_preserved"] and not typed_result["semantic"]

    marker = tmp_path / "should_not_exist"
    unsafe = case.source + f"\n__import__('pathlib').Path({str(marker)!r}).touch()\n"
    unsafe_result = patch_tasks.grade(case, "fenced", row(f"```python\n{unsafe.rstrip()}\n```"))
    assert not unsafe_result["parseable"]
    assert unsafe_result["unsafe_or_extra"]
    assert not marker.exists()


def test_replacement_rejects_multiple_matches_degenerate_and_malformed_operations():
    case = patch_tasks.cases("dev", patch_tasks.Selection.A, patch_tasks.Position.FIRST)[0]
    multiple = json.dumps({"find": "    return ", "replace": "    return not "})
    multiple_result = patch_tasks.grade(case, "replace", row(multiple))
    assert multiple_result["multiple_matches"]
    assert not multiple_result["applicable"]
    assert not multiple_result["semantic"]

    degenerate = json.dumps({"find": case.search, "replace": case.search})
    degenerate_result = patch_tasks.grade(case, "replace", row(degenerate))
    assert degenerate_result["contract"] and degenerate_result["degenerate"]
    assert not degenerate_result["applicable"]

    malformed = '{"find":"x","find":"y","replace":"z"}'
    malformed_result = patch_tasks.grade(case, "replace", row(malformed))
    assert not malformed_result["contract"]
    assert not malformed_result["semantic"]

    for malformed in (
        json.dumps({"find": case.search, "replace": case.approved_replacement, "extra": "value"}),
        json.dumps({"find": 1, "replace": case.approved_replacement}),
        json.dumps({"find": case.search, "replace": case.approved_replacement}) + " trailing text",
        f"```json\n{json.dumps({'find': case.search, 'replace': case.approved_replacement})}\n```",
    ):
        assert not patch_tasks.grade(case, "replace", row(malformed))["contract"]


def test_equivalent_python_implementation_passes_behavioral_checks():
    case = next(
        case
        for case in patch_tasks.cases("dev", patch_tasks.Selection.B, patch_tasks.Position.LAST)
        if case.family == "boundary" and "== LIMIT" in case.approved_replacement
    )
    alternate = case.approved_replacement.replace("score == LIMIT", "score >= LIMIT and score <= LIMIT")
    updated = patch_tasks.apply_literal_replace(case.source, case.search, alternate)
    result = patch_tasks.grade(case, "fenced", row(f"```python\n{updated.rstrip()}\n```"))

    assert alternate != case.approved_replacement
    assert result["parseable"] and result["requested"] and result["unchanged"]
    assert result["semantic"]


def test_changed_constant_fails_preservation_even_when_probed_behavior_matches():
    case = next(
        case
        for case in patch_tasks.cases("dev", patch_tasks.Selection.A, patch_tasks.Position.FIRST)
        if case.family == "boundary" and "score > LIMIT" in case.approved_replacement
    )
    updated = patch_tasks.apply_literal_replace(case.source, case.search, case.approved_replacement)
    limit_line = next(line for line in updated.splitlines() if line.startswith("LIMIT = "))
    limit = int(limit_line.removeprefix("LIMIT = "))
    changed_constant = updated.replace(limit_line, f"LIMIT = {limit + 1}", 1)
    changed_constant = changed_constant.replace("score > LIMIT\n", "score > LIMIT - 1\n", 1)
    changed_constant = changed_constant.replace("score > LIMIT + 1\n", "score > LIMIT\n", 1)

    result = patch_tasks.grade(case, "fenced", row(f"```python\n{changed_constant.rstrip()}\n```"))

    assert result["parseable"] and result["requested"] and result["unchanged"]
    assert not result["constants_preserved"]
    assert not result["semantic"]


def test_outputs_that_do_not_finish_are_not_scored_as_usable():
    case = patch_tasks.cases("dev", patch_tasks.Selection.A, patch_tasks.Position.FIRST)[0]
    for mode in patch_tasks.MODES:
        answer = successful_answer(case, mode)
        for response in (row(answer, finish="length"), row(answer, unclosed=True)):
            result = patch_tasks.grade(case, mode, response)
            assert not result["eligible"]
            assert not result["contract"]
            assert not result["applicable"]
            assert not result["semantic"]


def test_fenced_contract_rejects_extra_text_wrong_tags_and_multiple_blocks():
    case = patch_tasks.cases("dev", patch_tasks.Selection.A, patch_tasks.Position.FIRST)[0]
    correct = successful_answer(case, "fenced")
    responses = (
        f"before\n{correct}",
        f"{correct}\nafter",
        correct.replace("```python", "```py"),
        f"{correct}\n```python\npass\n```",
    )
    assert all(not patch_tasks.grade(case, "fenced", row(answer))["contract"] for answer in responses)


def test_conditional_sensitivity_is_opt_in_and_accepts_one_expression_alternatives():
    case = patch_tasks.cases("dev", patch_tasks.Selection.A, patch_tasks.Position.FIRST)[24]
    conditional = "    return load <= (LIMIT - RESERVE if priority else LIMIT)\n"
    updated = patch_tasks.apply_literal_replace(case.source, case.search, conditional)

    for mode in patch_tasks.MODES:
        answer = (
            f"```python\n{updated.rstrip()}\n```"
            if mode == "fenced"
            else json.dumps({"find": case.search, "replace": conditional})
        )
        output = row(answer)
        primary = patch_tasks.grade(case, mode, output)
        explicit_primary = patch_tasks.grade(case, mode, output, syntax=patch_tasks.Syntax.PRIMARY)
        sensitivity = patch_tasks.grade(case, mode, output, syntax=patch_tasks.Syntax.CONDITIONAL)

        assert primary == explicit_primary
        assert primary["contract"] and primary["applicable"]
        assert not primary["parseable"] and not primary["semantic"]
        assert sensitivity["contract"] and sensitivity["applicable"]
        assert sensitivity["parseable"] and sensitivity["requested"]
        assert sensitivity["unchanged"] and sensitivity["constants_preserved"]
        assert sensitivity["signatures_preserved"] and sensitivity["semantic"]


def test_conditional_sensitivity_rejects_non_boolean_tests_mixed_branches_calls_and_statements(tmp_path):
    case = patch_tasks.cases("dev", patch_tasks.Selection.A, patch_tasks.Position.FIRST)[24]
    marker = tmp_path / "must_not_exist"
    disallowed_lines = (
        "    return load <= LIMIT if 1 else load <= LIMIT - RESERVE\n",
        "    return priority if priority else 0\n",
        "    return load <= LIMIT if priority else missing_limit\n",
        f"    return load <= LIMIT if priority else __import__('pathlib').Path({str(marker)!r}).touch()\n",
    )
    for replacement in disallowed_lines:
        updated = patch_tasks.apply_literal_replace(case.source, case.search, replacement)
        answer = f"```python\n{updated.rstrip()}\n```"
        result = patch_tasks.grade(case, "fenced", row(answer), syntax=patch_tasks.Syntax.CONDITIONAL)
        assert result["contract"] and result["applicable"]
        assert not result["parseable"] and not result["semantic"]

    statements = "    if priority:\n" "        return load <= LIMIT - RESERVE\n" "    return load <= LIMIT\n"
    updated = patch_tasks.apply_literal_replace(case.source, case.search, statements)
    result = patch_tasks.grade(
        case,
        "fenced",
        row(f"```python\n{updated.rstrip()}\n```"),
        syntax=patch_tasks.Syntax.CONDITIONAL,
    )
    assert result["contract"] and result["applicable"]
    assert not result["parseable"] and not result["semantic"]
    assert not marker.exists()
