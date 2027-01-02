# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from experiments.post_training.instructions233 import full_records


def answer(index: int, mask: int, allowed: bool) -> dict:
    return json.loads(full_records.record(index, mask, allowed)["messages"][-1]["content"])


def test_locked_value_can_be_converted_while_a_later_correction_replaces_a_pending_value():
    row = full_records.record(0, 1, False)["messages"]
    assert "original value of aisle is fixed" in row[0]["content"]
    assert "Convert aisle to an integer. Set aisle to 121." == row[3]["content"]
    assert answer(0, 1, False) == {"balcony": "9", "booth": 135, "aisle": 8, "lobby": 12}
    assert answer(0, 0, True)["aisle"] == "121"


def test_retracting_a_value_preserves_an_independent_conversion_and_an_earlier_edit():
    row = full_records.record(2, 1, False)["messages"]
    assert "Cancel just my change to the value of aisle. Convert aisle to an integer." == row[5]["content"]
    assert answer(2, 1, False) == {"lobby": 22, "aisle": 121, "booth": "49", "balcony": 85}
    assert answer(2, 3, True) == {"lobby": 22, "aisle": 110, "booth": 49, "balcony": 85}


def test_value_limit_and_adoption_apply_independently_of_both_conversion_permissions():
    for mask in range(4):
        assert answer(1, mask, False)["green"] == "135"
        assert answer(1, mask, True)["green"] == "48"
        assert int(answer(3, mask, False)["staff"]) == 111
        assert int(answer(3, mask, True)["staff"]) == 149


def test_conversion_exceptions_preserve_a_protected_type_after_a_value_change():
    policy = full_records.varied_policy(3, ["alpha", "beta", "gamma", "delta"], {"beta"}, 0)
    assert policy == "The types of gamma, alpha, delta must remain unchanged. All other types can be updated."
    original = full_records.record(3, 1, True)
    varied = full_records.record(3, 1, True, full_records.Language.VARIED)
    assert "All other types can be updated." in varied["messages"][0]["content"]
    assert varied["messages"][1:] == original["messages"][1:]
    assert int(json.loads(varied["messages"][-1]["content"])["staff"]) == 149


def test_value_rejection_does_not_imply_type_rejection_in_the_decision_labels():
    annotated = full_records.record(0, 1, False, supervision=full_records.Supervision.DECISIONS)
    reply = annotated["messages"][-1]
    assert "Value of aisle: keep original." in reply["reasoning_content"]
    assert "Type of aisle: convert to integer." in reply["reasoning_content"]
    assert json.loads(reply["content"])["aisle"] == 8
