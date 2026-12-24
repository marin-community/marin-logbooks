# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from dataclasses import replace

from experiments.post_training.capabilities172 import carry_format as carry
from experiments.post_training.capabilities172 import owner, owner_choice
from experiments.post_training.capabilities172 import owner_results as study
from experiments.post_training.capabilities172.owner_results import Context


def _row(text: str) -> dict:
    return {
        "answer": text,
        "finish_reason": "stop",
        "flags": {"unclosed_think": False},
        "usage": {"prompt_tokens": 13, "completion_tokens": 9},
    }


def test_table_does_not_give_away_the_final_decision_and_single_turn_has_no_previous_answer():
    earlier = [owner.source(i) for i in range(24)] + owner_choice.sources() + carry.sources()
    facts = {owner_choice.facts(item.problem) for item in earlier}
    positions = Counter()
    seen = {}
    for t in study.trials():
        assert owner_choice.facts(t.item.problem) not in facts
        question = study.task(t, Context.HISTORY)
        assert question.messages == t.messages
        single = study.task(t, Context.SINGLE)
        assert len(single.messages) == 1
        assert single.messages[0]["content"] == t.item.problem + "\n" + t.messages[-1]["content"]
        lookup = study.task(t, Context.LOOKUP)
        assert lookup.messages[:2] == question.messages[:2]
        table, suffix = lookup.messages[-1]["content"].split("\n", 1)
        assert suffix == t.messages[-1]["content"]
        assert table == seen.setdefault(t.item.id, table)
        for option in t.item.targets:
            assert f"For {option.owner} the result is {option.result}." in table
        first = table.split("For ", 1)[1].split(" ", 1)[0]
        positions[t.item.domain, t.action, t.initial_format, t.target.owner, first == t.target.owner] += 1
    assert len(seen) == 96
    assert len(positions) == 48 and set(positions.values()) == {8}


def test_scores_charge_losses_on_previously_correct_items_and_classify_wrong_results():
    items = study.trials()
    rows = {study.task(t, k).id: _row(carry.render(t.target, t.current_format)) for k in Context for t in items}
    old, new, third = items[0], items[4], items[8]
    other = next(x for x in old.item.targets if x != old.target)
    wrong = replace(old.target, result=other.result)
    rows[study.task(old, Context.HISTORY).id] = _row(carry.render(wrong, old.current_format))
    neither = replace(new.target, result="Q")
    rows[study.task(new, Context.LOOKUP).id] = _row(carry.render(neither, new.current_format))
    rows[study.task(third, Context.GIVEN).id]["finish_reason"] = "length"
    scores = study.summarize(items, rows)
    change = scores["comparisons"]["history_to_lookup"]
    assert change["wins"] == change["losses"] == 1
    assert scores["changes"]["lookup"]["result_other/correct"] == 1
    assert scores["changes"]["lookup"]["correct/result_neither"] == 1
    assert scores["changes"]["given"]["correct/cutoff"] == 1
    assert scores["joint"]["given"]["correct"] == 95
    assert scores["joint"]["given"]["response_tokens"] == 384 * 9
    assert scores["joint"]["single"]["correct"] == 96
