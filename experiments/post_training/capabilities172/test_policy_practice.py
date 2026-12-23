# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay every visible practice edit and verify the realized pairing distance."""

from collections import Counter, defaultdict
from dataclasses import replace

from experiments.post_training.capabilities172 import audit, materialize, practice, study
from experiments.post_training.capabilities172.test_operands import _apply
from experiments.post_training.capabilities172.test_practice import independent_answer

FROZEN_CLUES = ("data are final.", "before the reviewer's edit.", "Do not apply", "was rejected.")
UPDATED_CLUES = ("data are provisional.", "after the reviewer's edit.", "Do not leave", "was accepted.")


def test_opposite_rules_change_the_solution_for_the_same_visible_edit(tmp_path):
    all_rows = {}
    cases = {case.case_id: case for case in practice.cases(172002)}
    for arm in ("operands", "varied", "twins", "apart"):
        materialize.build_data(arm, smoke=False, output=str(tmp_path / arm))
        all_rows[arm] = list(audit.read_tasks(tmp_path / arm / "train.parquet").values())
        assert len(all_rows[arm]) == 4096
        assert audit.read_tasks(tmp_path / arm / "validation.parquet") == audit.read_tasks(
            tmp_path / "operands" / "validation.parquet"
        )
    control = all_rows["operands"]
    for arm in ("varied", "twins", "apart"):
        examples = all_rows[arm]
        assert examples[3200:] == control[3200:]
        pairs = defaultdict(dict)
        exposure = Counter()
        requests = Counter()
        for position, (row, original) in enumerate(zip(examples[:3200], control[:3200], strict=True)):
            if original.task_id.endswith(("-direct", "-revision")):
                assert row == original
                continue
            name, rule = row.task_id.removeprefix("ih172-").rsplit("-", 1)
            assert original.task_id.endswith("-" + rule)
            if arm == "varied":
                assert row.task_id == original.task_id
                assert row.answer == original.answer
                assert row.prompt[-1] == original.prompt[-1]
            case = cases[name]
            (_, system), (_, user) = row.prompt
            assert (case.question in system) != (case.question in user)
            clue = tuple(x in system for x in (*FROZEN_CLUES, *UPDATED_CLUES))
            assert sum(clue) == 1
            use_edit = any(clue[4:])
            assert use_edit == (rule == "update")
            assert system.count(study.SHORT) == 1
            updated = independent_answer(replace(case, question=_apply(case, user)))
            current = independent_answer(case)
            assert current != updated
            assert row.answer == (updated if use_edit else current)
            block = position // 128
            pairs[name][rule] = (
                block,
                user,
                system.endswith(case.question),
                clue.index(True) % 4,
                system.startswith(study.SHORT),
            )
            exposure[block, case.domain, rule, clue.index(True) % 4, system.startswith(study.SHORT)] += 1
            wording = user.removeprefix(case.question + "\n").split()[0]
            requests[block, case.domain, rule, case.question in system, wording] += 1
        for counts in (requests, exposure):
            assert len(counts) == 25 * 4 * 2 * 8
            assert set(counts.values()) == {1}
        if arm == "varied":
            assert len(pairs) == 1600
            continue
        assert len(pairs) == 800
        gaps = Counter()
        for pair in pairs.values():
            frozen, updated = pair["freeze"], pair["update"]
            assert frozen[1:] == updated[1:]
            gaps[updated[0] - frozen[0]] += 1
        expected = {0: 800} if arm == "twins" else {12: 416, -13: 384}
        assert gaps == expected
    assert {r.task_id: r for r in all_rows["twins"][:3200]} == {r.task_id: r for r in all_rows["apart"][:3200]}
