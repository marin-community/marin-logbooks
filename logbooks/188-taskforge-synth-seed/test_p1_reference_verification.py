# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from p1_reference_verification import checked_reference_receipt, comparable_answer, reference_verdict
from verifyit.spec import NumericSpec


def test_independent_answer_disputes_wrong_reference_with_counterpart_agreement() -> None:
    spec = NumericSpec(expected="0.4838", tolerance_abs=0.0001, tolerance_rel=0)
    counter = tuple(comparable_answer(spec, reply) for reply in ("0.8301", "\\boxed{0.8301}", "0.79"))
    independent = comparable_answer(spec, "The answer is 0.8301.")
    assert reference_verdict(counter, independent, 0.0) == "DISPUTED"
    assert reference_verdict(counter, comparable_answer(spec, "0.4838"), 1.0) == "SUPPORTED"


def test_packet_rejects_a_disputed_reference_receipt() -> None:
    receipt = {
        "submission_sha256": "abc",
        "counterpart_answers": ["0.8301", "0.8301", "0.79"],
        "counterpart_model": "teacher-deepseek-v4.1",
        "counterpart_origin": "fresh_replay",
        "independent_model": "teacher-mistral-5-flash",
        "independent_answer": "0.8301",
        "independent_reward": 0.0,
        "verdict": "DISPUTED",
    }
    with pytest.raises(ValueError, match="disputed"):
        checked_reference_receipt(receipt, "abc", 3)
    receipt["verdict"] = "SUPPORTED"
    with pytest.raises(ValueError, match="disputed"):
        checked_reference_receipt(receipt, "abc", 3)
    receipt["independent_reward"] = 1.0
    assert checked_reference_receipt(receipt, "abc", 3) == {
        key: value for key, value in receipt.items() if key not in {"counterpart_model", "independent_model"}
    }
