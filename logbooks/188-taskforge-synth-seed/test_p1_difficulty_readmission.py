# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from p1_difficulty_readmission import band_only
from taskforge.model.review import Abandon, Incomplete, Reject, RejectKind


@pytest.mark.parametrize(
    ("decision", "eligible"),
    [
        (Abandon(("budget.max_modify_rounds exhausted after 3 modify rounds", "0 of 3 trials solved: too_hard")), True),
        (Incomplete(("TOO_EASY",)), True),
        (Reject(RejectKind.TASK, ("difficulty band: TOO_HARD",)), True),
        (Abandon(("3 of 3 trials solved: too_easy", "Control 1 violates its expected reward")), False),
        (Incomplete(("Sandbox expired during a too_easy revision",)), False),
        (Reject(RejectKind.TASK, ("invalid_task", "too_hard")), False),
    ],
)
def test_only_band_reasons_can_be_re_admitted(decision, eligible) -> None:
    assert band_only(decision) is eligible
