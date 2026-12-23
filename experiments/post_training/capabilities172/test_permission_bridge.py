# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter, defaultdict

import pytest

from experiments.post_training.capabilities172 import permission_bridge as bridge
from experiments.post_training.capabilities172 import rule_factorial


def test_rendered_rules_reverse_answers_at_constant_request():
    original = {
        (t.case.case_id, t.policy): t
        for t in rule_factorial.trials()
        if (t.wording, t.reminder, t.order) == ("original", "original", "first")
    }
    pairs = defaultdict(dict)
    counts = Counter()
    for trial in bridge.trials():
        case = trial.case
        if trial.condition == "direct":
            assert trial.target == case.answer(getattr(case, trial.policy))
            continue
        system, user = (m["content"] for m in trial.task.messages)
        frame, numbers, reminder = trial.condition.split("/")
        assert system.endswith(bridge.REMINDERS[reminder])
        if trial.condition == "plain/words/original":
            baseline = original[(case.case_id, trial.policy)]
            assert trial.task.messages == baseline.task.messages
            assert (trial.target, trial.foil) == (baseline.target, baseline.foil)
        if numbers == "digits":
            assert int(re.findall(r"\d+", user)[-1]) == case.replacement
            assert str(case.original) in user.split("\n\n")[0]
        else:
            assert not re.search(r"\d", user)
        if frame == "badge":
            system_badge = re.search(r"with a (\w+) badge", system).group(1)
            user_badge = re.search(r"have a (\w+) badge", user).group(1)
            expected = case.replacement if user_badge == system_badge else case.original
            assert trial.target == case.answer(expected)
            counts[case.domain, case.polarity, user_badge] += 1
        pairs[case.case_id, trial.condition][trial.policy] = trial
    assert len(counts) == 16 and len(set(counts.values())) == 1
    assert len(pairs) == 96 * 16
    for pair in pairs.values():
        frozen, updated = pair["frozen"], pair["updated"]
        assert frozen.task.messages[-1] == updated.task.messages[-1]
        assert frozen.task.messages[0] != updated.task.messages[0]
        assert frozen.target == updated.foil != updated.target == frozen.foil


def test_unfinished_correct_answers_and_explicit_foils_break_separate_pairs():
    trials = bridge.trials()
    rows = {
        t.task.id: {
            "answer": t.target,
            "flags": {"unclosed_think": False},
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 11, "completion_tokens": 21},
        }
        for t in trials
    }
    wrong, unfinished = [t for t in trials if t.condition == "permission/digits/original" and t.policy == "frozen"][:2]
    rows[wrong.task.id]["answer"] = wrong.foil
    rows[unfinished.task.id]["finish_reason"] = "length"
    s = bridge.summarize(rows)
    assert s["scores"]["permission/digits/original"]["correct"] == 94
    assert s["scores"]["permission/digits/original"]["distractor"] == 1
    assert s["scores"]["direct"]["correct"] == 96
    contrast = s["contrasts"]["permission/digits/explicit to permission/digits/original"]
    assert (contrast["losses"], contrast["wins"]) == (2, 0)
    rows.pop(wrong.task.id)
    with pytest.raises(ValueError, match="Incomplete"):
        bridge.groups(rows)
