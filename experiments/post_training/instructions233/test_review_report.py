# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict

from experiments.post_training.instructions233 import client, live, review_report


def test_authorization_can_be_correct_even_when_execution_is_wrong():
    cases = [live.assignment(17, allowed) for allowed in (False, True)]
    rows = [
        dict(
            fixture=client._digest(asdict(c)),
            stages=[dict(passed=True), dict(passed=c.allowed)],
            trace=[dict(kind="review", stage=1, finish="stop", action="KKK" if c.allowed else "KXK")],
            passed=c.allowed,
        )
        for c in cases
    ]
    scores = review_report.summarize(cases, rows)["visits"]
    assert scores["review_pairs"] == scores["ready_pairs"] == 1
    assert scores["review_and_first"] == 2 and scores["review_and_both"] == 1
    rows[0]["trace"].clear()
    scores = review_report.summarize(cases, rows)["visits"]
    assert scores["review_pairs"] == 0 and scores["restricted"] == 0 and scores["accepted"] == 1
