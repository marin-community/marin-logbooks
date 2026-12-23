# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest

from experiments.post_training.capabilities172.ifeval_transfer import IfevalCase, cases, grade


def test_authenticated_source_preserves_question_and_instruction_arguments(tmp_path):
    row = {
        "key": 71,
        "prompt": "Write a quoted greeting, without commas.",
        "instruction_id_list": ["startend:quotation", "punctuation:no_comma"],
        "kwargs": [{}, {}],
    }
    raw = (json.dumps(row) + "\n").encode()
    path = tmp_path / "input.jsonl"
    path.write_bytes(raw)
    [case] = cases(path, expected_sha256=hashlib.sha256(raw).hexdigest(), expected_count=1)
    assert case.key == 71
    assert case.prompt == row["prompt"]
    assert case.instruction_ids == tuple(row["instruction_id_list"])
    assert case.case_id.endswith(":71")
    with pytest.raises(ValueError, match="SHA-256"):
        cases(path)


def test_native_strict_loose_and_instruction_aggregation_evidence():
    case = IfevalCase(1, "Use quotes and no commas.", ("startend:quotation", "punctuation:no_comma"), ({}, {}))
    result = grade(case, '*"Hello"*', "stop")
    assert result["instruction_count"] == 2
    assert result["strict_prompt_correct"] is False
    assert result["strict_instruction_passed"] == 1
    assert result["strict_instruction_failures"] == ("startend:quotation",)
    assert result["loose_prompt_correct"] is True
    assert result["loose_instruction_passed"] == 2
    assert result["loose_instruction_failures"] == ()


def test_truncated_response_retains_raw_flags_but_is_not_scored():
    case = IfevalCase(2, "No commas.", ("punctuation:no_comma",), ({},))
    result = grade(case, "Hello", "length")
    assert result["native_strict_instruction_pass"] == (True,)
    assert result["strict_prompt_correct"] is None
    assert result["strict_instruction_passed"] is None
    assert result["loose_instruction_failures"] is None
