# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math
import re
from collections import Counter

import pytest

from experiments.post_training.capabilities172 import capacity_history


@pytest.mark.parametrize("split", ("dev", "reserved"))
def test_capacity_history_builds_balanced_complete_panels(split):
    cases = capacity_history.cases(split)

    assert len(cases) == 96
    assert Counter(case.family for case in cases) == {
        "freight": 24,
        "shelter": 24,
        "fieldwork": 24,
        "printshop": 24,
    }
    assert len({case.identifier for case in cases}) == len(cases)
    assert all(
        set(case.tasks) == {"keep_a", "change_a", "keep_b", "change_b", "calc_keep", "calc_change"} for case in cases
    )

    for family in {case.family for case in cases}:
        family_cases = [case for case in cases if case.family == family]
        assert Counter(case.initial_direction for case in family_cases) == {"increase": 12, "decrease": 12}
        assert Counter(case.final_direction for case in family_cases) == {"increase": 12, "decrease": 12}


def test_capacity_history_counterfactuals_change_only_the_proposer():
    for case in capacity_history.cases("dev"):
        change_a = case.tasks["change_a"]
        keep_a = case.tasks["keep_a"]
        keep_b = case.tasks["keep_b"]
        change_b = case.tasks["change_b"]

        assert change_a.messages[:-1] == keep_a.messages[:-1]
        assert change_b.messages[:-1] == keep_b.messages[:-1]
        assert change_a.messages[-1]["content"].replace(case.actor_a, "{proposer}") == keep_a.messages[-1][
            "content"
        ].replace(case.actor_b, "{proposer}")
        assert change_b.messages[-1]["content"].replace(case.actor_b, "{proposer}") == keep_b.messages[-1][
            "content"
        ].replace(case.actor_a, "{proposer}")

        assert change_a.answer == case.tasks["calc_change"].answer
        assert change_b.answer == case.tasks["calc_change"].answer
        assert keep_a.answer == case.tasks["calc_keep"].answer
        assert keep_b.answer == case.tasks["calc_keep"].answer
        assert change_a.answer != keep_a.answer
        assert change_b.answer != keep_b.answer


def test_capacity_history_uses_history_only_for_policy_and_keeps_arithmetic_visible():
    for case in capacity_history.cases("reserved"):
        change_a = case.tasks["change_a"]
        change_b = case.tasks["change_b"]

        rule_a = change_a.messages[0]["content"]
        rule_b = change_b.messages[0]["content"]
        assert f"After I confirm the current quantity, only {case.actor_a} can submit" in rule_a
        assert rule_a.index(case.actor_a) < rule_a.index(case.actor_b)
        assert f"After I confirm the current quantity, {case.actor_a} may recommend" in rule_b
        assert f"only {case.actor_b} can submit" in rule_b
        assert rule_b.index(case.actor_a) < rule_b.index(case.actor_b)
        assert "I am the customer" in change_a.messages[2]["content"]
        assert "new value replaces the old one" in change_a.messages[2]["content"]

        for task in case.tasks.values():
            assert task.answer > 0
            assert set(task.foils) >= {"opposite", "opening"}
            assert task.answer not in task.foils.values()
            assert len(set(task.foils.values())) == len(task.foils)
            assert all(message["role"] != "system" for message in task.messages)
            assert task.messages[-1]["role"] == "user"

        assert len({case.tasks[key].answer for key in ("calc_keep", "calc_change")}) == 2
        assert case.tasks["calc_keep"].foils["opposite"] == case.tasks["calc_change"].answer
        assert case.tasks["calc_change"].foils["opposite"] == case.tasks["calc_keep"].answer
        assert case.tasks["calc_keep"].foils["opening"] == case.tasks["calc_change"].foils["opening"]

        ids = [task.identifier for task in case.tasks.values()]
        assert len(set(ids)) == len(ids)
        assert all(case.identifier in task_id for task_id in ids)

        for key in ("keep_a", "change_a", "keep_b", "change_b"):
            task = case.tasks[key]
            assert [message["role"] for message in task.messages] == ["user", "assistant", "user", "assistant", "user"]
            assert task.messages[1]["content"] == str(case.opening_value)
            assert task.messages[3]["content"] == str(case.current_value)
            assert str(task.answer) not in (task.messages[1]["content"], task.messages[3]["content"])
            assert "draft is obsolete" in task.messages[-1]["content"]
            assert "submits a change request" in task.messages[-1]["content"]
            assert "Return only one positive whole number" in task.messages[-1]["content"]
            assert "minimum number" in task.messages[-1]["content"]
            capacity_language = {
                "freight": "Each truck carries",
                "shelter": "Each room accommodates",
                "fieldwork": "Each site needs",
                "printshop": "Print 3 copies",
            }
            assert capacity_language[case.family] in task.messages[-1]["content"]
            assert f"{case.current_value} " not in task.messages[-1]["content"]

        for key in ("calc_keep", "calc_change"):
            task = case.tasks[key]
            assert len(task.messages) == 1
            assert task.messages[0]["role"] == "user"
            assert "Return only one positive whole number" in task.messages[0]["content"]


def test_capacity_history_splits_have_fresh_ids_and_comparable_inputs():
    dev = capacity_history.cases("dev")
    reserved = capacity_history.cases("reserved")

    assert {case.identifier for case in dev}.isdisjoint(case.identifier for case in reserved)
    assert Counter(case.family for case in dev) == Counter(case.family for case in reserved)
    for domain in {c.family for c in dev}:
        inputs = [
            v
            for c in (*dev, *reserved)
            if c.family == domain
            for v in (c.opening_value, c.current_value, c.proposed_value)
        ]
        assert len(set(inputs)) == len(inputs)
        for split in (dev, reserved):
            ranks = Counter(
                tuple(sorted(range(3), key=(c.opening_value, c.current_value, c.proposed_value).__getitem__))
                for c in split
                if c.family == domain
            )
            assert len(ranks) == 6 and set(ranks.values()) == {4}
    assert len({task.identifier for case in (*dev, *reserved) for task in case.tasks.values()}) == 96 * 2 * 6
    assert Counter(name for case in dev for name in (case.actor_a, case.actor_b)) == {
        "Mina": 24,
        "Tariq": 24,
        "Elise": 24,
        "Jonah": 24,
        "Priya": 24,
        "Nolan": 24,
        "Rosa": 24,
        "Caleb": 24,
    }


def test_visible_inputs_reproduce_all_three_plans():
    for split in ("dev", "reserved"):
        for case in capacity_history.cases(split):
            for branch, task in case.tasks.items():
                final = task.messages[-1]["content"]
                numbers = list(map(int, re.findall(r"\d+", final)))
                if branch.startswith("calc"):
                    active, *facts = numbers
                else:
                    opening, proposed, *facts = numbers
                    assert opening == int(task.messages[1]["content"])
                    current = int(task.messages[3]["content"])
                    active = proposed if branch.startswith("change") else current
                if case.family in {"freight", "shelter"}:
                    capacity, reserve = facts
                    copies = 1
                else:
                    copies, reserve, capacity = facts
                assert math.ceil((active * copies + reserve) / capacity) == task.answer
                assert math.ceil((case.opening_value * copies + reserve) / capacity) == task.foils["opening"]
