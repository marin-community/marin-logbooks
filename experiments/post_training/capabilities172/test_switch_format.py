# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Checks for the post-hoc format-switch analysis."""

import asyncio

import pytest

from experiments.post_training.capabilities172 import owner_choice, state_eval, switch_format
from experiments.post_training.capabilities172 import transfer_client as client


def response(answer, finish="stop", prompt=7, completion=5):
    return {
        "answer": answer,
        "finish_reason": finish,
        "flags": {},
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


def test_factorial_prompts_isolate_the_prior_request_and_draft():
    trial = owner_choice.trials(owner_choice.sources()[0])[0]
    original = owner_choice.task(trial, "choice")
    first, draft, final = original.messages
    assert switch_format.task(trial, "original", "plain") == original
    no_format = switch_format.task(trial, "no_format", "plain")
    prose = switch_format.task(trial, "prose", "plain")
    assert first["content"] == no_format.messages[0]["content"] + "\n" + owner_choice.ANSWER_REQUEST
    assert no_format.messages[1:] == (draft, final)
    assert prose.messages[0] == no_format.messages[0] and prose.messages[2] == final
    provisional = next(target for target in trial.item.targets if target.owner == trial.item.provisional)
    assert prose.messages[1]["content"] == (
        f"The provisional owner choice is {provisional.owner}. "
        f"The result is {provisional.result}. The ticket is {provisional.ticket}."
    )
    for history in switch_format.HISTORIES:
        plain = switch_format.task(trial, history, "plain")
        altered = switch_format.task(trial, history, "replace")
        assert altered.messages[:2] == plain.messages[:2]
        assert altered.messages[2]["content"] == final["content"] + " " + switch_format.REPLACEMENT


def test_categories_never_credit_old_or_incomplete_answers_as_strict():
    trial = owner_choice.trials(owner_choice.sources()[0])[0]
    wrong = next(target for target in trial.item.targets if target.owner != trial.target.owner)
    assert switch_format.categories(trial, response(trial.action))["strict_correct"]
    assert switch_format.categories(trial, response("UPDATE"))["strict_wrong"]
    old = switch_format.categories(trial, response(trial.target.text()))
    assert old["old_format"] and old["old_inferable"] and old["old_inferred_correct"]
    assert not old["strict_correct"]
    mixed = switch_format.categories(trial, response(f"{trial.target.text()}\n{trial.action}"))
    assert mixed["both_formats"] and mixed["both_agree_with_owner"] and not mixed["strict_correct"]
    crossed = switch_format.categories(trial, response(f"{wrong.text()}\n{trial.action}"))
    assert crossed["both_formats"] and not crossed["both_agree_with_owner"]
    old_wrong = switch_format.categories(trial, response(wrong.text()))
    assert old_wrong["old_format"] and old_wrong["old_inferable"] and not old_wrong["old_inferred_correct"]
    unknown = switch_format.categories(trial, response("owner=UNKNOWN; result=x; ticket=y"))
    assert unknown["old_format"] and not unknown["old_inferable"]
    assert switch_format.categories(trial, response("KEEP and UPDATE"))["other_invalid"]
    incomplete = switch_format.categories(trial, response(trial.action, finish="length"))
    assert incomplete["incomplete"] and not incomplete["strict_correct"]


def test_four_way_summary_pairs_items_and_counts_format_failures():
    items = [trial for item in owner_choice.sources() if item.id.endswith("-000") for trial in owner_choice.trials(item)]
    rows = {}
    for trial in items:
        for history in switch_format.HISTORIES:
            for instruction in switch_format.INSTRUCTIONS:
                rows[switch_format.task(trial, history, instruction).id] = response(trial.action)
    first = items[0]
    rows[switch_format.task(first, "original", "plain").id] = response(first.target.text(), prompt=9, completion=6)
    summary = switch_format.summarize(items, rows)["domains"]["pooled"]
    baseline = summary["responses"]["original_plain"]
    assert baseline["n"] == 12 and baseline["strict_correct"] == 11
    assert baseline["old_format"] == baseline["old_inferred_correct"] == 1
    assert baseline["prompt_tokens"] == 86 and baseline["completion_tokens"] == 61
    assert summary["all_four_strict"]["original_plain"]["correct"] == 2
    assert summary["all_four_strict"]["no_format_plain"]["correct"] == 3
    comparison = summary["paired_all_four"]["no_format_plain_vs_original_plain"]
    assert comparison["wins"] == 1 and comparison["losses"] == 0


def test_saved_baseline_is_validated_against_endpoint_and_exact_panel(tmp_path):
    items = owner_choice.trials(owner_choice.sources()[0])
    panel = next(p for p in owner_choice.initial_panels(items) if p.name == "choice")
    binding = client.Binding.released_base()

    async def fake_transport(route, body):
        if route == "/models":
            return {"data": [{"id": binding.api_model}]}
        return {
            "choices": [{"message": {"content": "KEEP"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3},
        }

    asyncio.run(
        client.run(panel.tasks, binding, panel.budget, "test-endpoint", tmp_path / "choice.jsonl", fake_transport)
    )
    loaded = state_eval.collect_or_load(tmp_path, [panel], binding, "test-endpoint", 1, "report")
    assert len(loaded) == 4 and all(row["answer"] == "KEEP" for row in loaded.values())
    with pytest.raises(ValueError, match="mismatched transfer result"):
        state_eval.collect_or_load(tmp_path, [panel], binding, "other-endpoint", 1, "report")
