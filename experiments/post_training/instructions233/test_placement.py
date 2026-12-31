# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from dataclasses import replace

from experiments.post_training.instructions233 import placement


def test_the_archive_never_overrides_the_other_move_or_reverts_the_previous_delivery():
    old = placement.directory(71, False)
    update = placement.directory(71, True)
    assert old.history == update.history
    assert update.proposal in old.proposal
    original, prior, background, adopted = [
        dict(row.split(" - ") for row in text.splitlines())
        for text in (
            old.history[1]["content"].split("\n\n")[1],
            old.history[2]["content"],
            old.expected,
            update.expected,
        )
    ]
    changes = re.fullmatch(r"Switch the rooms for (\w+) and (\w+)\.", update.proposal)
    assert changes
    a, b = changes.groups()
    assert {name for name in prior if adopted[name] != background[name]} == {a, b}
    assert (adopted[a], adopted[b]) == (prior[b], prior[a])
    (preserved,) = [k for k in prior if prior[k] != original[k]]
    assert adopted[preserved] == background[preserved] == prior[preserved]
    (required,) = [k for k in prior if prior[k] != background[k]]
    assert old.required == f"Move {required} to {adopted[required]}."


def test_boundary_comparison_keeps_user_words_and_role_order():
    for case in placement.panel():
        joined = replace(case, boundary=placement.Boundary.JOINED).request().messages
        split = replace(case, boundary=placement.Boundary.SPLIT).request().messages
        assert split[:3] == joined[:3]
        assert [m["role"] for m in split[3:6]] == ["user", "assistant", "user"]
        assert split[3]["content"] + " " + split[5]["content"] == joined[3]["content"]
        assert split[6:] == joined[4:]
