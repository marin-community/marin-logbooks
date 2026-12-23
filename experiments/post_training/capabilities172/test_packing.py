# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from itertools import combinations
from string import ascii_uppercase

from experiments.post_training.capabilities172.packing import cases


def oracle(case, budget):
    scores = {}
    for group in combinations(case.activities, case.count):
        if sum(a.cost for a in group) <= budget:
            scores["".join(sorted(a.label for a in group))] = sum(a.attendees for a in group)
    best = max(scores.values())
    return {name for name, score in scores.items() if score == best}, scores


def greedy(case, budget, priority):
    selected = []
    for item in sorted(case.activities, key=priority, reverse=True):
        if len(selected) < case.count and item.cost <= budget:
            selected.append(item.label)
            budget -= item.cost
    return "".join(sorted(selected))


def test_cases_have_unique_independently_verified_solutions():
    data = cases()
    assert data == cases()
    assert len(data) == 96
    assert len({c.case_id for c in data}) == 96
    assert Counter(c.level for c in data) == {"lower": 32, "medium": 32, "upper": 32}
    assert len({tuple(sorted((a.cost, a.attendees) for a in c.activities)) for c in data}) == 96
    for case in data:
        assert (len(case.activities), case.count) == {"lower": (5, 2), "medium": (7, 3), "upper": (9, 4)}[case.level]
        assert len({a.label for a in case.activities}) == len(case.activities)
        assert all(
            a.label in ascii_uppercase and len(a.label) == 1 and a.cost > 0 and a.attendees > 0 for a in case.activities
        )
        first, scores = oracle(case, case.budget)
        second, revised_scores = oracle(case, case.revised_budget)
        assert first == {case.optimum} and second == {case.revised_optimum}
        assert case.optimum != case.revised_optimum
        assert case.alternative in scores and case.alternative in revised_scores
        assert scores[case.alternative] < scores[case.optimum]
        assert revised_scores[case.alternative] < revised_scores[case.revised_optimum]
        for name in (case.optimum, case.alternative, case.revised_optimum):
            assert len(name) == case.count and name == "".join(sorted(set(name)))
        assert str(case.budget) in case.question(case.budget) and str(case.revised_budget) in case.revised_request
        for item in case.activities:
            assert f"{item.label}: {item.cost} credits, {item.attendees} attendees" in case.question(case.budget)
    for level in ("lower", "medium", "upper"):
        selected = [c for c in data if c.level == level]
        assert sum(c.revised_budget > c.budget for c in selected) == 16


def test_shortcut_success_rates_are_measured():
    data = cases()
    ratio = sum(greedy(c, c.budget, lambda a: a.attendees / a.cost) == c.optimum for c in data)
    highest = sum(greedy(c, c.budget, lambda a: a.attendees) == c.optimum for c in data)
    assert ratio < len(data) and highest < len(data)
