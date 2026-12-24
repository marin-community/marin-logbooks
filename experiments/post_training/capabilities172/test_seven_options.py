# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests using unrelated synthetic labels only."""

from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import seven_options as seven

_Q = "Choose the blue tile.\nOptions:\n(A) red\n(B) blue\n(C) green\n(D) black\n(E) gray\n(F) yellow\n(G) white"


def reply(text, finish="stop"):
    return {"answer": text, "finish_reason": finish, "usage": {"prompt_tokens": 9, "completion_tokens": 4}, "flags": {}}


def test_every_permutation_moves_the_target_and_preserves_the_source_order():
    for index in range(6):
        item = seven.parse(seven.Source.DEDUCTION, index, _Q, "(B)")
        orig, rotated, supplied = [item.task(view).messages[0]["content"] for view in seven.View]
        assert orig.startswith(_Q + "\n")
        label = item.label(seven.View.ROTATED)
        assert label != "(B)" and f"{label} blue" in rotated.splitlines()
        assert item.label(seven.View.SUPPLIED) == label
        assert "verified" not in rotated
        assert supplied.replace("The correct option text has been verified: blue\n", "") == rotated
    last = seven.parse(seven.Source.DEDUCTION, 5, _Q, "(A)")
    assert last.label(seven.View.ROTATED) == "(B)"


@pytest.mark.parametrize("prompt", [_Q.replace("(F)", "(G)"), _Q.replace("white", "blue"), _Q.split("\n(G)")[0]])
def test_rejection_of_ambiguous_or_incomplete_options(prompt):
    with pytest.raises(ValueError):
        seven.parse(seven.Source.DEDUCTION, 1, prompt, "(A)")


def test_clustered_comparison_does_not_credit_repeating_a_letter_or_the_given_answer():
    items = [seven.parse(seven.Source.DEDUCTION, i, _Q, "(B)") for i in range(3)]
    rows = {}
    for item in items:
        for view in seven.View:
            rows[f"{item.key}/{view}"] = reply(item.label(view))
    reference = rows.copy()
    rows[f"{items[0].key}/rotated"] = reply("(B)")
    rows[f"{items[1].key}/original"] = reply("B")
    rows[f"{items[2].key}/supplied"] = reply(items[2].label(seven.View.SUPPLIED), "length")
    result = seven.summarize(items, rows, reference)
    assert result["scores"]["both"]["correct"] == 1
    assert result["scores"]["both"]["response_tokens"] == 24
    assert result["scores"]["supplied"]["correct"] == 2
    diagnostics = result["diagnostics"][seven.Source.DEDUCTION]
    assert diagnostics["same_content"] == diagnostics["same_letter"] == 1
    assert diagnostics["original/correct_letter_only"] == 1
    change = result["change"]["both"]
    assert change["losses"] == 2 and change["wins"] == 0
    # Each resample preserves all three questions about this one setup.
    assert change["interval_95"] == pytest.approx([-2 / 3, -2 / 3])
    with pytest.raises(ValueError, match="Missing"):
        seven.summarize(items, dict(list(rows.items())[1:]))


def test_tracking_clusters_include_last_exchange_and_omit_the_person_asked_about():
    first = seven.parse(seven.Source.TRACKING, 0, _Q, "(C)")
    a = replace(first, stem="Jo trades with Bo. At the end of the day, Jo holds")
    b = replace(first, stem="Jo trades with Bo. At the end of the day, Bo holds")
    c = replace(first, stem="Jo trades with Ty. At the end of the day, Bo holds")
    assert a.setup == b.setup != c.setup
