# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import module_format
from experiments.post_training.hierarchy163 import transfer


def test_only_a_lone_closer_is_recovered_and_never_awarded_primary_credit():
    case = transfer.cases("program")[0]
    good = case.expected.strip()
    invalid = good + "\n```"
    result = module_format.grade(case, "raw", invalid)
    assert not result.correct and not result.contract and result.stray_line and result.after_removal
    assert not module_format.grade(case, "raw", case.original + "\n```").after_removal
    assert not module_format.grade(case, "fenced", invalid + "\n```").after_removal
    assert not module_format.grade(case, "raw", "Here you go\n" + invalid).after_removal


def test_contracts_disagree_on_same_correct_behavior():
    case = transfer.cases("program")[0]
    code = case.expected.strip()
    block = f"```python\n{code}\n```"
    assert module_format.grade(case, "raw", code).contract
    assert not module_format.grade(case, "fenced", code).contract
    assert module_format.grade(case, "fenced", block).contract
    assert not module_format.grade(case, "raw", block).contract
    assert all(module_format.grade(case, "original", s).contract for s in (code, block))
