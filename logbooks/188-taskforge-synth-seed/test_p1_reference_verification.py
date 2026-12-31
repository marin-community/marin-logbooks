# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from p1_reference_verification import (
    checked_reference_receipt,
    comparable_answer,
    reference_format_hint,
    reference_verdict,
)
from verifyit.spec import JudgeField, JudgeSpec, MathSpec, NumericSpec


def test_independent_answer_disputes_wrong_reference_with_counterpart_agreement() -> None:
    spec = NumericSpec(expected="0.4838", tolerance_abs=0.0001, tolerance_rel=0)
    counter = tuple(comparable_answer(spec, reply) for reply in ("0.8301", "\\boxed{0.8301}", "0.79"))
    independent = comparable_answer(spec, "The answer is 0.8301.")
    assert reference_verdict(spec, counter, independent, 0.0) == "DISPUTED"
    assert reference_verdict(spec, counter, comparable_answer(spec, "0.4838"), 1.0) == "SUPPORTED"


def test_reference_dispute_compares_each_numeric_field_with_its_tolerance() -> None:
    spec = JudgeSpec(
        rubric="checklist",
        answer_fields=(
            JudgeField("Gamma", expected="89.7", tolerance_rel=0.005),
            JudgeField("S0", expected="0.0271", tolerance_abs=0.0001),
            JudgeField("direction", criterion="Names the direction of the flux."),
        ),
    )
    counter = tuple(comparable_answer(spec, '{"Gamma":89.7,"S0":-0.0287,"direction":"outward"}') for _ in range(3))
    independent = comparable_answer(spec, '{"S0":-0.0287,"Gamma":89.8,"direction":"outward"}')
    assert reference_verdict(spec, counter, independent, 0.0) == "DISPUTED"


def test_reference_votes_compare_math_equivalence_instead_of_spelling() -> None:
    spec = MathSpec(r"3/4", reject_conflicting_boxes=True)
    counter = tuple(comparable_answer(spec, reply) for reply in ("0.5", r"\[\frac{1}{2}\]", r"\boxed{x=1/2}"))
    independent = comparable_answer(spec, r"\boxed{\frac{2}{4}}")
    assert reference_verdict(spec, counter, independent, 0.0) == "DISPUTED"


def test_boxed_equation_agreement_is_supported() -> None:
    spec = MathSpec(r"\frac{22-\pi^2}{18}", reject_conflicting_boxes=True)
    reply = r"\boxed{\frac{|M_{+-}|}{|M_{++}|}=\frac{22-\pi^2}{18}}"
    value = comparable_answer(spec, reply)
    assert value == (spec.expected,)
    assert reference_verdict(spec, (value,) * 3, value, 1.0) == "SUPPORTED"


def test_punctuation_is_not_reference_evidence() -> None:
    spec = MathSpec("4", reject_conflicting_boxes=True)
    missing = comparable_answer(spec, r"\]")
    assert reference_verdict(spec, (missing, missing, missing), missing, 0.0) == "INVALID_EVIDENCE"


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
    with pytest.raises(ValueError, match="disputed"):
        checked_reference_receipt(receipt, "abc", 3, require_fieldwise=True)
    assert checked_reference_receipt(receipt, "abc", 3) == {
        key: value for key, value in receipt.items() if key not in {"counterpart_model", "independent_model"}
    }


def test_reference_retry_names_json_fields_without_revealing_their_values() -> None:
    spec = JudgeSpec(
        rubric="checklist",
        answer_fields=(JudgeField("pressure", expected="37.025"), JudgeField("why", criterion="Explains the effect.")),
    )
    hint = reference_format_hint(spec)
    assert "pressure, why" in hint
    assert "37.025" not in hint
