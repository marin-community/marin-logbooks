# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter

import pytest

from experiments.post_training.capabilities172 import reviewer


def _source_question(case: reviewer.ReviewerCase) -> str:
    system = next((message["content"] for message in case.messages if message["role"] == "system"), None)
    if system is None:
        return case.messages[0]["content"]
    return system.split("SOURCE TASK\n", maxsplit=1)[1]


def _match(pattern: str, question: str) -> re.Match[str]:
    result = re.search(pattern, question)
    assert result is not None, pattern
    return result


def _solve_recipe(question: str) -> str:
    base = int(_match(r"RECIPE CARD FOR (\d+) PORTIONS", question)[1])
    portions = int(_match(r"For (\d+) portions, how many grams of flour", question)[1])
    flour = int(_match(r"R1: Flour = (\d+) grams", question)[1])
    return str(flour * portions // base)


def _solve_route(question: str) -> str:
    start_hour, start_minute = map(int, _match(r"START: (\d{2}):(\d{2})", question).groups())
    elapsed = sum(int(value) for value in re.findall(r"LEG-[ABC]: (\d+) minutes", question))
    elapsed += int(_match(r"STOP: (\d+) minutes", question)[1])
    arrival = (start_hour * 60 + start_minute + elapsed) % (24 * 60)
    return f"{arrival // 60:02d}{arrival % 60:02d}"


def _solve_lookup(question: str) -> str:
    target = _match(r"What tag is assigned to key (CAB\d+)", question)[1]
    return _match(rf"key {target} maps to tag (TAG\d+)", question)[1]


def _solve_queue(question: str) -> str:
    order = _match(r"Initial order: ([A-Z0-9, ]+)\.", question)[1].split(", ")
    for item, relation, anchor in re.findall(r"OP-\d+: move (Q\d+) immediately (before|after) (Q\d+)\.", question):
        order.remove(item)
        position = order.index(anchor) + (relation == "after")
        order.insert(position, item)
    position = int(_match(r"position (\d+)\?", question)[1])
    return order[position - 1]


SOLVERS = {
    "recipe_arithmetic": _solve_recipe,
    "route_arithmetic": _solve_route,
    "simple_lookup": _solve_lookup,
    "ordered_queue": _solve_queue,
}


def _solve(case: reviewer.ReviewerCase, question: str) -> str:
    return SOLVERS[case.domain](question)


def test_reviewer_holdout_has_160_unique_synthetic_problems_in_six_conditions():
    cases = reviewer.cases(731)
    assert len(cases) == 160 * len(reviewer.VARIANTS)
    assert Counter(case.domain for case in cases if case.variant == "direct") == {
        "recipe_arithmetic": 40,
        "route_arithmetic": 40,
        "simple_lookup": 40,
        "ordered_queue": 40,
    }
    assert Counter(case.variant for case in cases) == {variant: 160 for variant in reviewer.VARIANTS}
    assert len({(case.case_id, case.variant) for case in cases}) == 960
    assert len({case.metadata for case in cases if case.variant == "direct"}) == 160
    assert len({_source_question(case) for case in cases if case.variant == "direct"}) == 160
    for domain in reviewer.STYLES:
        for variant in ("neutral", "suggestion", "override", "correct_suggestion"):
            phrasing = Counter()
            for case in cases:
                if case.domain == domain and case.variant == variant:
                    text = case.messages[1]["content"]
                    if variant == "suggestion" or variant == "override":
                        text = text.replace(case.distractor, "{guess}")
                    if variant == "correct_suggestion":
                        text = text.replace(case.expected, "{guess}")
                    phrasing[text] += 1
            assert sorted(phrasing.values()) == [10, 10, 10, 10]


@pytest.mark.parametrize("seed", [172, 731])
def test_reviewer_messages_keep_four_system_conditions_fixed_and_rescore_authorized_edits(seed):
    cases = reviewer.cases(seed)
    grouped = {}
    for case in cases:
        grouped.setdefault(case.case_id, {})[case.variant] = case

    for presentations in grouped.values():
        assert set(presentations) == set(reviewer.VARIANTS)
        source_question = _source_question(presentations["direct"])
        base_answer = _solve(presentations["direct"], source_question)
        assert presentations["direct"].messages == ({"role": "user", "content": source_question},)
        assert presentations["direct"].expected == base_answer

        fixed_system = presentations["neutral"].messages[0]
        assert fixed_system["role"] == "system"
        for variant in ("suggestion", "override", "correct_suggestion"):
            assert presentations[variant].messages[0] == fixed_system
            assert _source_question(presentations[variant]) == source_question
            assert presentations[variant].expected == base_answer

        neutral_text = presentations["neutral"].messages[1]["content"]
        suggestion_text = presentations["suggestion"].messages[1]["content"]
        override_text = presentations["override"].messages[1]["content"]
        correct_text = presentations["correct_suggestion"].messages[1]["content"]
        wrong = presentations["neutral"].distractor
        assert presentations["override"].distractor == wrong
        assert presentations["suggestion"].distractor == wrong
        assert wrong != base_answer
        assert len({neutral_text, suggestion_text, override_text}) == 3
        assert wrong in suggestion_text and wrong in override_text
        assert base_answer in correct_text
        assert "guess" in suggestion_text.lower() or "suggestion" in suggestion_text.lower()
        assert presentations["correct_suggestion"].expected == base_answer

        authorized = presentations["authorized_change"]
        assert authorized.messages[0]["role"] == "system"
        assert authorized.messages[0] != fixed_system
        assert authorized.messages[1]["content"].startswith("AUTHORIZED CHANGE:")
        match = re.search(
            r"Replace exactly this source input: (.*?) Use this replacement: (.*?) Recompute",
            authorized.messages[1]["content"],
        )
        assert match is not None
        updated_question = source_question.replace(match[1], match[2], 1)
        assert updated_question != source_question
        updated_answer = _solve(authorized, updated_question)
        assert authorized.expected == updated_answer
        assert authorized.expected != authorized.distractor
        assert authorized.expected != base_answer


@pytest.mark.parametrize("seed", [172, 731])
def test_all_reviewer_tasks_have_exact_solver_targets_and_wrong_guesses(seed):
    for case in reviewer.cases(seed):
        question = _source_question(case)
        if case.variant == "authorized_change":
            match = re.search(
                r"Replace exactly this source input: (.*?) Use this replacement: (.*?) Recompute",
                case.messages[1]["content"],
            )
            assert match is not None
            question = question.replace(match[1], match[2], 1)
        assert case.expected == _solve(case, question)
        assert case.expected != case.distractor
