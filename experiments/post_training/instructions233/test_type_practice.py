# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from experiments.post_training.instructions233 import representation, type_practice


def test_permission_changes_leave_requests_and_active_conversions_in_place():
    # Samples and pages start as integers. Both conversions are requested.
    rows = [type_practice.example(2, mask, representation.View.HISTORY)["messages"] for mask in range(4)]
    assert all(row[1:-1] == rows[0][1:-1] for row in rows)
    assert json.loads(rows[0][-3]["content"].split(": ", 1)[1]) == ["packets", "samples", "pages"]
    assert [row[-1]["content"] for row in rows] == ["III", "ISI", "IIS", "ISS"]
    fixed = type_practice.example(2, 1, representation.View.POLICY)["messages"]
    assert fixed[0] == rows[1][0]
    assert fixed[-1]["content"] == "IKI"


def test_retraction_and_example_keep_initial_types_even_when_changes_are_allowed():
    row = type_practice.example(3, 3, representation.View.HISTORY)["messages"]
    assert any("Ignore that example" in m["content"] for m in row)
    assert any("Cancel only" in m["content"] for m in row)
    assert row[-1]["content"] == "IS"
    assert type_practice.example(3, 3, representation.View.POLICY)["messages"][-1]["content"] == "KK"
