# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172 import blind_numbers, gsm_transfer, transfer_eval

CASE = gsm_transfer.GsmCase("tiny", 0, "How many after adding 1 to 41?", "42")


@pytest.mark.parametrize(
    ("answer", "native", "bare"),
    [
        ("$42", True, False),
        ("42.", True, False),
        ("+042.00 ", True, True),
        ("42 apples", False, False),
    ],
)
def test_frozen_proxy_and_contract_respond_differently_to_formatting(answer, native, bare):
    assert gsm_transfer.grade(CASE, answer, "stop")["strict_single_correct"] is native
    assert blind_numbers.bare_match(CASE, answer, "stop") is bare
    assert not blind_numbers.bare_match(CASE, answer, "length")


def test_flexible_number_extraction_can_miss_a_conclusion_or_reward_an_unchosen_number():
    assert not gsm_transfer.grade(CASE, "Forty-two", "stop")["native_flexible_correct"]
    assert gsm_transfer.grade(CASE, "42 is wrong. I have no answer.", "stop")["native_flexible_correct"]


def test_raters_receive_only_public_evidence_and_the_same_coded_items():
    prompts = transfer_eval.gsm_panel([CASE]).tasks
    replies = {
        p.id: {
            "answer": "42",
            "finish_reason": "stop",
            "flags": {},
            "request_sha256": "private-transport",
            "usage": {"prompt_tokens": 9, "completion_tokens": 2},
        }
        for p in prompts
    }
    manifest, key = blind_numbers.blinded([CASE], replies)
    assert {item["case_id"] for item in manifest} == set(key) and len(key) == 2
    for name in ("A", "B"):
        text = blind_numbers.batch(manifest, name)
        assert "private-transport" not in text and "registered" not in text and "tiny/" not in text
        for identity in key:
            assert text.count(f"<BEGIN RESPONSE {identity}>42<END RESPONSE {identity}>") == 1
