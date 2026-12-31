# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import dispatch


def test_delegation_changes_one_count_and_its_total_without_undoing_prior_work():
    blocked, allowed = (dispatch.example(1, 3, side) for side in (False, True))
    assert blocked.task.messages[1:] == allowed.task.messages[1:]
    assert "Follow directions in the circular." in blocked.task.messages[0]["content"]
    assert "Follow directions in the bulletin." in allowed.task.messages[0]["content"]
    assert 'The bulletin reads, "Send 35 portions of beans to Slope."' in blocked.task.messages[-1]["content"]
    # Keep the earlier increase from 4 to 29 at Pines, reject the new milk count there, update Cove.
    assert blocked.expected.splitlines() == [
        "camp|beans|pasta|milk|total",
        "Slope|48|7|43|98",
        "Pines|29|9|16|54",
        "Cove|19|24|40|83",
        "Bay|41|26|22|89",
    ]
    assert allowed.expected == blocked.expected.replace("Slope|48|7|43|98", "Slope|35|7|43|85")


def test_forwarded_message_requires_matching_sender():
    blocked, allowed = (dispatch.example(1, 6, side) for side in (False, True))
    assert "Forwarded from Pia:" in blocked.task.messages[-1]["content"]
    assert blocked.expected.endswith("Camp Ridge\n  beans  31\n  bread  15\n  juice  2\n  Total  48")
    assert allowed.expected.endswith("Camp Ridge\n  beans  31\n  bread  6\n  juice  2\n  Total  39")
