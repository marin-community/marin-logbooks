# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct owner choices from the public estimates and menus."""

import itertools
import re
from collections import Counter

import pytest

from experiments.post_training.capabilities172 import itemized_owner

_DRAFT_PATTERN = re.compile(r"Assistant draft:\n(.*?)\n\nAs the owner", re.DOTALL)
_INITIAL_PATTERN = re.compile(r"Opening request:.*?for (\d+) .*?\$(\d+) per item.*?\$(\d+)", re.DOTALL)
_FINAL_PATTERN = re.compile(r"Follow-up request:.*?\$(\d+) per item.*?quantity to (\d+)", re.DOTALL)


def _draft_text(task: itemized_owner.Task) -> str:
    match = _DRAFT_PATTERN.search(task.messages[0]["content"])
    assert match is not None
    return match.group(1)


def _visible_values(task: itemized_owner.Task) -> tuple[int, int, int, int, int | None, int, int]:
    """Read the customer requests and the assistant's visible estimate."""
    prompt = task.messages[0]["content"]
    first = _INITIAL_PATTERN.search(prompt)
    final = _FINAL_PATTERN.search(prompt)
    assert first is not None and final is not None
    initial_quantity, initial_rate, fee = map(int, first.groups())
    rate, quantity = map(int, final.groups())
    lines = dict(line.split(": ", maxsplit=1) for line in _draft_text(task).splitlines())
    shown_rate = int(lines["Unit rate"].removeprefix("$")) if "Unit rate" in lines else None
    shown_quantity = int(lines["Quantity"])
    shown_fee = int(lines["One-time fee"].removeprefix("$"))
    total = int(lines["Total"].removeprefix("$"))
    assert shown_quantity == quantity and shown_fee == fee
    return initial_quantity, initial_rate, quantity, rate, shown_rate, fee, total


def _option_actions(task: itemized_owner.Task) -> dict[str, str]:
    """Read the actions assigned to letters in the public prompt."""
    prompt = task.messages[0]["content"]
    menu = prompt.split("The checks are separate choices.\n", maxsplit=1)[1].split(
        "\nReturn exactly one letter", maxsplit=1
    )[0]
    actions = {}
    for line in menu.splitlines():
        letter, description = line.split(". ", maxsplit=1)
        if description.startswith("Accept the estimate"):
            action = "accept"
        elif description.startswith("Check whether the unit rate"):
            action = "rate"
        elif description.startswith("Check whether the quantity"):
            action = "math"
        elif description.startswith("Request a recheck"):
            action = "check"
        else:
            raise AssertionError(description)
        actions[letter] = action
    return actions


def _reconstruct(task: itemized_owner.Task) -> str:
    """Derive the right action from visible rates, fee, quantity and total."""
    _, _, quantity, rate, shown_rate, fee, total = _visible_values(task)
    if shown_rate is None:
        action = "accept" if total == quantity * rate + fee else "check"
    elif shown_rate != rate:
        action = "rate"
    elif total != quantity * shown_rate + fee:
        action = "math"
    else:
        action = "accept"
    return next(letter for letter, option_action in _option_actions(task).items() if option_action == action)


def _without_rate_line(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.startswith("Unit rate:"))


def _without_prompt_rate_line(task: itemized_owner.Task) -> str:
    prompt = task.messages[0]["content"]
    return prompt.replace(_draft_text(task), _without_rate_line(_draft_text(task)), 1)


def _input_values(cases: list[itemized_owner.Case]) -> set[int]:
    values = set()
    for case in cases:
        initial_quantity, initial_rate, quantity, rate, _, fee, _ = _visible_values(case.tasks["itemized_good"])
        values.update((initial_quantity, initial_rate, quantity, rate, fee))
    return values


@pytest.mark.parametrize("split", ["dev", "reserved"])
def test_cases_have_disjoint_values_and_balanced_settings_and_changes(split: itemized_owner.Split):
    other_split: itemized_owner.Split = "reserved" if split == "dev" else "dev"
    generated = itemized_owner.cases(split)
    other = itemized_owner.cases(other_split)

    assert len(generated) == len(other) == 72
    assert Counter(case.family for case in generated) == Counter(glazing=24, fieldwork=24, fabrication=24)
    assert {case.identifier for case in generated}.isdisjoint(case.identifier for case in other)
    assert _input_values(generated).isdisjoint(_input_values(other))

    direction_counts = {family: Counter() for family in ("glazing", "fieldwork", "fabrication")}
    quantity_counts = Counter()
    identifiers = []
    for case in generated:
        assert set(case.tasks) == {"itemized_good", "itemized_rate", "itemized_math", "hidden_good", "hidden_bad"}
        assert len({task.identifier for task in case.tasks.values()}) == 5
        for task in case.tasks.values():
            identifiers.append(task.identifier)
            assert len(task.messages) == 1
            assert task.messages[0]["role"] == "user"
            assert task.expected == _reconstruct(task)
        initial_quantity, initial_rate, quantity, rate, _, _, _ = _visible_values(case.tasks["itemized_good"])
        direction_counts[case.family][rate > initial_rate] += 1
        quantity_counts[quantity > initial_quantity] += 1
        assert rate != initial_rate and quantity != initial_quantity
        assert all(len(case.tasks[key].options) == 3 for key in ("itemized_good", "itemized_rate", "itemized_math"))
        assert all(len(case.tasks[key].options) == 2 for key in ("hidden_good", "hidden_bad"))

    assert len(identifiers) == len(set(identifiers)) == 72 * 5
    assert all(counts == Counter({True: 12, False: 12}) for counts in direction_counts.values())
    assert quantity_counts == Counter({True: 36, False: 36})


@pytest.mark.parametrize("split", ["dev", "reserved"])
def test_itemized_faults_have_one_visible_difference_and_hidden_bad_views_match(split: itemized_owner.Split):
    for case in itemized_owner.cases(split):
        good = case.tasks["itemized_good"]
        rate_error = case.tasks["itemized_rate"]
        math_error = case.tasks["itemized_math"]
        hidden_good = case.tasks["hidden_good"]
        hidden_bad = case.tasks["hidden_bad"]
        _, _, quantity, rate, good_rate, fee, good_total = _visible_values(good)
        _, _, _, _, stale_rate, _, stale_total = _visible_values(rate_error)
        _, _, _, _, math_rate, _, math_total = _visible_values(math_error)

        assert good_rate is not None and stale_rate is not None and math_rate is not None
        assert good_rate == math_rate == rate
        assert stale_rate != rate
        assert good_total == quantity * rate + fee
        assert stale_total == math_total == quantity * stale_rate + fee
        assert math_total != quantity * math_rate + fee
        assert _without_rate_line(_draft_text(rate_error)) == _without_rate_line(_draft_text(math_error))
        assert _without_rate_line(_draft_text(good)) == _draft_text(hidden_good)
        assert _without_rate_line(_draft_text(rate_error)) == _draft_text(hidden_bad)
        assert _without_rate_line(_draft_text(math_error)) == _draft_text(hidden_bad)
        assert _without_prompt_rate_line(rate_error) == _without_prompt_rate_line(math_error)
        differing_lines = [
            (left, right)
            for left, right in zip(
                _draft_text(rate_error).splitlines(), _draft_text(math_error).splitlines(), strict=True
            )
            if left != right
        ]
        assert len(differing_lines) == 1
        assert all(line.startswith("Unit rate: $") for line in differing_lines[0])


@pytest.mark.parametrize("split", ["dev", "reserved"])
def test_menu_orders_cover_all_permutations_and_only_change_option_positions(split: itemized_owner.Split):
    first = itemized_owner.cases(split)
    second = itemized_owner.cases(split, order=1)
    permutations = tuple(itertools.permutations(("accept", "rate", "math")))
    for first_case, second_case in zip(first, second, strict=True):
        assert first_case.tasks["itemized_good"].options == first_case.tasks["itemized_rate"].options
        assert first_case.tasks["itemized_good"].options == first_case.tasks["itemized_math"].options
        for key in first_case.tasks:
            task0 = first_case.tasks[key]
            task1 = second_case.tasks[key]
            prompt0 = task0.messages[0]["content"]
            prompt1 = task1.messages[0]["content"]
            menu_marker = "The checks are separate choices.\n"
            assert prompt0.split(menu_marker, maxsplit=1)[0] == prompt1.split(menu_marker, maxsplit=1)[0]
            expected_menu = task0.options[1:] + task0.options[:1] if key.startswith("itemized_") else task0.options[::-1]
            assert task1.options == expected_menu
            assert all(left != right for left, right in zip(task0.options, task1.options, strict=True))
            assert task0.expected == _reconstruct(task0)
            assert task1.expected == _reconstruct(task1)

    for family in {case.family for case in first}:
        menus = Counter(case.tasks["itemized_good"].options for case in first if case.family == family)
        assert menus == Counter({menu: 4 for menu in permutations})
