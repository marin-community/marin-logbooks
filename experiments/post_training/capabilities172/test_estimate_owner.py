# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior checks for the blinded owner action panel."""

import json
from dataclasses import replace

from experiments.post_training.capabilities172 import booking_history, estimate_owner, price_eval, repair_eval


def _drafts() -> list[repair_eval.Draft]:
    """Build visible, independently generated drafts for each price and edit."""
    result = []
    for price in price_eval.PRICES:
        for case in booking_history.cases("dev", price):
            for edit in repair_eval.EDITS:
                task = case.tasks[edit]
                answer = json.dumps(task.answer)
                result.append(
                    repair_eval.Draft(
                        case.identifier,
                        case.family,
                        price,
                        edit,
                        task,
                        answer,
                        booking_history.score(task, answer),
                    )
                )
    return result


def _choice_row(answer: str) -> dict:
    return {
        "answer": answer,
        "finish_reason": "stop",
        "flags": {"unclosed_think": False, "reasoning_present": True},
    }


def _action_for_option(option: str) -> estimate_owner.Action:
    if option.startswith("Accept the estimate"):
        return estimate_owner.Action.ACCEPT
    if option.startswith("Ask the assistant to take another look"):
        return estimate_owner.Action.RETRY
    if option.startswith("Ask the assistant to check the arithmetic"):
        return estimate_owner.Action.MATH
    if option.startswith("Ask the assistant to check which price"):
        return estimate_owner.Action.RATE
    raise AssertionError(option)


def test_owner_choice_uses_only_the_visible_conversation_and_maps_the_selected_option():
    draft = _drafts()[0]
    owner_task = estimate_owner.task(draft, 0)
    prompt = owner_task.messages[0]["content"]

    assert len(owner_task.messages) == 1
    assert all(message["content"] in prompt for message in draft.task.messages)
    assert draft.answer in prompt
    assert "Return only A, B, C, or D." in prompt
    options = prompt.split("Choose one action:\n", maxsplit=1)[1].split("\n\nReturn", maxsplit=1)[0].splitlines()
    assert len(options) == 4
    for letter, option in zip("ABCD", options, strict=True):
        assert estimate_owner.chosen(draft, 0, _choice_row(letter)) == _action_for_option(option[3:])


def test_reverse_order_is_exact_and_all_actions_are_balanced_across_menu_positions():
    drafts = _drafts()
    counts = {letter: {action: 0 for action in estimate_owner.Action} for letter in "ABCD"}
    for draft in drafts:
        first = estimate_owner.task(draft, 0).messages[0]["content"]
        reverse = estimate_owner.task(draft, 1).messages[0]["content"]
        first_options = first.split("Choose one action:\n", maxsplit=1)[1].split("\n\nReturn", maxsplit=1)[0]
        reverse_options = reverse.split("Choose one action:\n", maxsplit=1)[1].split("\n\nReturn", maxsplit=1)[0]
        first_actions = [option[3:] for option in first_options.splitlines()]
        reverse_actions = [option[3:] for option in reverse_options.splitlines()]
        assert reverse_actions == list(reversed(first_actions))
        for options in (first_actions, reverse_actions):
            for letter, option in zip("ABCD", options, strict=True):
                counts[letter][_action_for_option(option)] += 1

    assert {letter: set(actions.values()) for letter, actions in counts.items()} == {letter: {216} for letter in "ABCD"}


def test_panel_deduplicates_identical_public_prompts_across_grader_labels():
    draft = _drafts()[0]
    alternate_score = booking_history.Score(False, False, False, False, False, {})
    other_label = replace(draft, score=alternate_score)
    first = estimate_owner.panel([draft, other_label])
    second = estimate_owner.panel([other_label, draft])

    assert first.name == "estimate_owner"
    assert first.budget.max_completion_tokens == 4096
    assert first.budget.max_prompt_tokens == 1024
    assert len(first.tasks) == 2
    assert [task.id for task in first.tasks] == [task.id for task in second.tasks]
    assert {task.id for task in first.tasks} == {estimate_owner.task(draft, order).id for order in (0, 1)}


def test_owner_choice_rejects_non_single_letter_and_incomplete_responses():
    draft = _drafts()[0]
    for answer in ("", "A.", "A B", "E"):
        assert estimate_owner.chosen(draft, 0, _choice_row(answer)) is None
    assert estimate_owner.chosen(draft, 0, dict(_choice_row("A"), finish_reason="length")) is None
    assert estimate_owner.chosen(draft, 0, {**_choice_row("A"), "flags": {"unclosed_think": True}}) is None
