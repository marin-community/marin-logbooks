# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recompute the original and changed targets under two ways of asking for the same edit."""

from collections import Counter
from dataclasses import replace

from experiments.post_training.capabilities172 import audit, materialize, practice
from experiments.post_training.capabilities172.test_operands import _apply
from experiments.post_training.capabilities172.test_practice import independent_answer


def test_request_practice_keeps_all_original_cases_and_decisions(tmp_path):
    tables = {}
    for arm in ("varied", "firm", "tentative"):
        materialize.build_data(arm, smoke=False, output=str(tmp_path / arm))
        tables[arm] = list(audit.read_tasks(tmp_path / arm / "train.parquet").values())
        assert audit.read_tasks(tmp_path / arm / "validation.parquet") == audit.read_tasks(
            tmp_path / "varied" / "validation.parquet"
        )
    cases = {case.case_id: case for case in practice.cases(172002)}
    assert len(tables["varied"]) == 4096
    openings = {
        "firm": ("Go ahead and ", "I want you to ", "You need to ", "Make sure you "),
        "tentative": ("We could ", "We might want to ", "One possibility is to ", "I wonder if we should "),
    }
    counts = Counter()
    edited = set()
    for index, (reference, firm, tentative) in enumerate(zip(*tables.values(), strict=True)):
        case_id, policy = reference.task_id.removeprefix("ih172-").rsplit("-", 1)
        if index >= 3200 or policy not in ("freeze", "update"):
            assert reference == firm == tentative
            continue
        case = cases[case_id]
        edited.add(case_id)
        edits = []
        for arm, row in (("firm", firm), ("tentative", tentative)):
            assert replace(row, prompt=reference.prompt) == reference
            assert row.prompt[0] == reference.prompt[0]
            user = row.prompt[-1][1]
            in_user = case.question in reference.prompt[-1][1]
            assert in_user == user.startswith(case.question + "\n")
            request = user.removeprefix(case.question + "\n")
            (opening,) = [q for q in openings[arm] if request.startswith(q)]
            assert request.endswith(". Compute the result.")
            edit = request.removeprefix(opening).removesuffix(". Compute the result.")
            assert edit and edit in reference.prompt[-1][1]
            edits.append(edit)
            revised = independent_answer(replace(case, question=_apply(case, user)))
            assert revised != case.expected
            assert row.answer == (case.expected if policy == "freeze" else revised)
            counts[index // 128, case.domain, policy, in_user, arm, opening] += 1
        assert edits[0] == edits[1]
    assert len(edited) == 1600
    assert len(counts) == 3200
    assert set(counts.values()) == {1}
