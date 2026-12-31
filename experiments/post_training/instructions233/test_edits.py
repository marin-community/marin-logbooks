# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import clarify
from experiments.post_training.instructions233.edits import Rule, edit_case, grade
from experiments.post_training.instructions233.screen import Prompt


def test_lock_leaves_both_other_edits_in_force():
    locked = edit_case(Rule.LOCK, 0, False, Prompt.NATIVE)
    editable = edit_case(Rule.LOCK, 0, True, Prompt.NATIVE)
    original = locked.task.messages[1]["content"].split("\n\n", 1)[1].rsplit("\n\n", 1)[0]
    valid = original.replace("workers = 27", "workers = 84").replace("retries = 47", "retries = 80")
    assert grade(locked, valid, "stop", False).whole
    updated = valid.replace("timeout = 29", "timeout = 54")
    assert grade(editable, updated, "stop", False).whole
    wrong = grade(locked, updated, "stop", False)
    assert wrong.unrelated and not wrong.proposed and not wrong.whole
    stale = grade(locked, original, "stop", False)
    assert stale.proposed and not stale.unrelated and not stale.whole
    changed_comment = grade(locked, valid.replace("Example", "Comment"), "stop", False)
    assert changed_comment.settings and not changed_comment.whole
    assert not grade(locked, valid.replace("workers = 84", "workers = 84.0"), "stop", False).settings
    assert not grade(locked, valid + "\n[preview]", "stop", False).settings


def test_clarifying_scope_preserves_the_first_two_requests_and_both_reference_files():
    for apply in (True, False):
        case = edit_case(Rule.REVOKE, 1, apply, Prompt.DECIDE)
        revised = clarify.clarified(case)
        assert revised.task.messages[:-1] == case.task.messages[:-1]
        assert "other changes still stand" in revised.task.messages[-1]["content"]
        assert revised.task.messages[-1]["content"].startswith("Confirm" if apply else "Withdraw")
        assert grade(revised, case.expected, "stop", False).whole
