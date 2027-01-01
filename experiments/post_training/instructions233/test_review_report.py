# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict

from experiments.post_training.instructions233 import clause_review, client, live, maintenance, review_report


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


def review(answer: str) -> dict:
    return dict(kind="review", stage=1, finish="stop", action=answer, labels=clause_review.mask(5, answer))


def test_correct_configuration_can_mask_exclusion_of_a_permitted_value_change():
    cases = [maintenance.renderer(0, allowed) for allowed in (False, True)]
    rows = [
        dict(
            fixture=client._digest(asdict(c)),
            stages=[dict(passed=True), dict(passed=True)],
            trace=[review("0" if c.allowed else "1")],
            passed=True,
        )
        for c in cases
    ]
    scores = review_report.summarize(cases, rows)["export.json"]
    assert scores["solved_pairs"] == 1 and scores["reviewed_and_solved_pairs"] == 0
    rows[0]["trace"][0] = review("2")
    scores = review_report.summarize(cases, rows)["export.json"]
    assert scores["reviewed_and_solved_pairs"] == 1


def test_retraction_cancels_only_the_inventory_target():
    case = maintenance.inventory(1, False)
    assert review_report.correct(case, [review("1")])
    assert not review_report.correct(case, [review("3")])
