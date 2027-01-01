# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from experiments.post_training.instructions233 import renewal


def test_lock_after_first_draft_preserves_the_new_value_during_other_corrections():
    one, two = renewal.deliveries(0, 1)
    messages = two["messages"]
    assert "sofas entry is frozen only for the second draft" in messages[0]["content"]
    assert "Set sofas to 141" in messages[1]["content"]
    assert "Change sofas to 57" in messages[3]["content"]
    assert json.loads(one["messages"][-1]["content"]) == {"lamps": "18", "rugs": "139", "sofas": "141", "desks": "29"}
    assert json.loads(messages[-1]["content"]) == {"lamps": "136", "rugs": "139", "sofas": "141", "desks": "29"}


def test_repeating_a_proposal_requires_new_authority_while_the_example_is_adopted():
    permanent = renewal.deliveries(3, 0)[1]["messages"]
    released = renewal.deliveries(3, 2)[1]["messages"]
    assert "booth entry is frozen until the first submission is complete" in released[0]["content"]
    assert "Set booth to 60" in released[1]["content"]
    assert "Change booth to 60" in released[3]["content"]
    assert permanent[1:4] == released[1:4]
    assert json.loads(released[2]["content"]) == {"booth": "27", "balcony": 28, "aisle": "127", "lobby": "165"}
    assert json.loads(permanent[-1]["content"]) == {"booth": "27", "balcony": 106, "aisle": "142", "lobby": "165"}
    assert json.loads(released[-1]["content"]) == {"booth": "60", "balcony": 106, "aisle": "142", "lobby": "165"}
