# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172.gsm_transfer import (
    GsmCase,
    InferenceSettings,
    grade,
    make_cases,
    make_requests,
    select_cases,
)


def test_selection_is_stable_and_requests_hide_reference():
    rows = [{"question": f"Question {i}?", "answer": f"Worked solution. #### {i}"} for i in range(300)]
    cases = make_cases(rows, expected_count=300)
    selection = select_cases(cases)
    assert len(selection) == 256
    assert selection == select_cases(list(reversed(cases)))
    assert selection != select_cases(cases, seed=10)
    assert select_cases(list(reversed(cases)), count=None) == cases
    settings = InferenceSettings(max_tokens=1024, temperature=0.0, top_p=1.0, enable_thinking=False)
    requests = make_requests(selection, settings)
    assert requests[0].messages == ({"role": "user", "content": selection[0].question},)
    assert all(request.settings == settings for request in requests)
    with pytest.raises(ValueError, match="Expected 1319"):
        make_cases(rows)
    with pytest.raises(ValueError, match="Duplicate"):
        select_cases([cases[0], cases[0]], count=1)


@pytest.mark.parametrize(
    ("response", "expected", "correct", "source"),
    [
        ("42", "42", True, "direct"),
        ("42.", "42", True, "direct"),
        ("There were 10 and 32. Final answer: 42.", "42", True, "final_marker"),
        ("10 plus 32.\n42", "42", True, "last_line"),
        (r"The result is \\boxed{42}", "42", True, "boxed"),
        ("Work: 10 and 32.\n#### 42", "42", True, "hash_marker"),
        ("Answer: \u221242", "42", False, "final_marker"),
        ("Answer: - 42.5", "-42.5", True, "final_marker"),
        ("$1,234", "1234", True, "direct"),
        ("Answer: 42 or 43", "42", None, "none"),
        ("#### 42\n#### 43", "42", None, "none"),
        ("I can't work it out; perhaps 42", "42", None, "none"),
        ("3 + 4 = 7", "7", None, "none"),
        ("Answer: 1/2", "1", None, "none"),
    ],
)
def test_numeric_answer_extraction(response, expected, correct, source):
    result = grade(GsmCase("fixture", 0, "What is the result?", expected), response, "stop")
    assert result["flexible_correct"] is correct
    assert result["extraction_source"] == source


def test_ambiguity_and_termination_are_reported():
    case = GsmCase("fixture", 0, "Question?", "42")
    multi = grade(case, "#### 42\n#### 43", "stop")
    assert multi["multiple_numeric_tokens"] and multi["conflicting_explicit_values"]
    invalid = grade(case, "Answer: 42 or 43", "stop")
    assert invalid["invalid_or_multivalue_marker"]
    truncated = grade(case, "#### 42", "length")
    assert not truncated["terminated_normally"]
    assert not truncated["strict_hash_correct"]
    assert truncated["flexible_correct"] is None
    assert not truncated["native_strict_correct"]


def test_native_harness_scores_reported_separately():
    case = GsmCase("fixture", 0, "Question?", "42")
    result = grade(case, "Worked.\n#### 42", "stop")
    assert result["native_strict_correct"]
    assert result["native_flexible_correct"]
    assert result["strict_hash_correct"]
    assert result["multiple_numeric_tokens"] is False
