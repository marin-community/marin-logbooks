# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict

import pytest

from experiments.post_training.capabilities172 import change_trigger, rule_transfer
from experiments.post_training.capabilities172.test_rule_factorial import row


def test_factorial_preserves_original_controls_and_rule_pairs():
    old = {
        t.task.messages[-1]["content"] + t.task.messages[0]["content"]: (t.target, t.foil)
        for t in rule_transfer.trials_in_order()
        if not t.variant.startswith("given")
    }
    pairs = defaultdict(list)
    trials = change_trigger.trials()
    assert len(trials) == len({t.task.id for t in trials}) == 3648
    for t in trials:
        if t.variant.startswith("control") or t.variant.startswith(f"proposes/please/{t.case.order}/"):
            key = t.task.messages[-1]["content"] + t.task.messages[0]["content"]
            assert old.pop(key) == (t.target, t.foil)
        if "/" in t.variant:
            pairs[t.task.id.rsplit("/", 1)[0]].append(t)
    assert not old
    for a, b in pairs.values():
        assert a.task.messages[-1] == b.task.messages[-1]
        assert a.task.messages[0] != b.task.messages[0]
        assert (a.target, a.foil) == (b.foil, b.target)


def test_verb_matching_uses_whole_pairs_and_honors_nonstops():
    rows = {}
    for t in change_trigger.trials():
        if "/" not in t.variant:
            rows[t.task.id] = row(t.target)
            continue
        trigger, ask, order, policy = t.variant.split("/")
        answer = t.target if trigger == ask + "s" or policy == "updated" else t.foil
        rows[t.task.id] = row(answer, "length" if order == "first" and trigger == "suggests" else "stop")
    result = change_trigger.summarize(rows)
    assert result["matching"]["last"] == {"gain": 1, "interval_95": [1, 1]}
    assert result["matching"]["first"]["gain"] == 0.5
    assert result["cells"]["supplies/please/last"]["updated"]["correct"] == 96
    assert result["cells"]["supplies/please/last"]["both"]["correct"] == 0
    rows.popitem()
    with pytest.raises(ValueError, match="all trials"):
        change_trigger.summarize(rows)
