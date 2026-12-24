# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172 import parcel_budget, parcel_tracking


def test_match_allowance_and_prompts_and_keep_seven_calls_together():
    items = parcel_tracking.inventories()[:3]
    answer = {item.key: item.answer for item in items}
    rows = {}
    original = {task.id: task.messages for item in items for task in item.tasks()}
    standard, extended, bins = parcel_budget.panels(items)
    assert extended.budget.max_completion_tokens == 7 * bins.budget.max_completion_tokens == 7168
    assert standard.budget.max_completion_tokens == 4096
    for plan in (standard, extended, bins):
        for task in plan.tasks:
            key, view = task.id.rsplit("/", 1)
            assert task.messages == original[f"{key}/{view.split('_')[0]}"]
            text = answer[key]
            if view.startswith("bin-"):
                text = text[int(view[-1]) - 1]
            if key == items[0].key and view == "whole_standard":
                text = " ".join(text)
            if key == items[1].key and view == "whole_extended":
                text = items[1].middle
            cutoff = key == items[2].key and view == "bin-4"
            rows[task.id] = {
                "answer": text,
                "finish_reason": "length" if cutoff else "stop",
                "usage": {"prompt_tokens": 12, "completion_tokens": 5},
                "flags": {},
            }
    d = parcel_budget.summarize(items, rows)
    change = d["change"]["whole_extended_to_assembled"]
    assert (change["wins"], change["losses"]) == (1, 1)
    assert d["change"]["whole_standard_to_whole_extended"]["losses"] == 1
    assert d["scores"]["final_standard"]["correct"] == 3
    assert d["scores"]["assembled"]["prompt_tokens"] == 21 * 12
    assert d["scores"]["assembled"]["response_tokens"] == 21 * 5
    assert d["bins"]["correct"] == 20
    del rows[f"{items[2].key}/bin-4"]
    with pytest.raises(ValueError, match="all bins"):
        parcel_budget.summarize(items, rows)
