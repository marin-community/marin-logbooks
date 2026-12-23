# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter

from experiments.post_training.capabilities172 import rule_transfer as candidate


def test_design_is_balanced_and_pairs_hold_user_fixed():
    cases = candidate.cases()
    assert len(cases) == len({c.case_id for c in cases}) == 96
    assert len({(c.domain, c.base, c.original, c.replacement) for c in cases}) == 96
    assert Counter((c.domain, c.original < c.replacement, c.order, c.polarity) for c in cases) == {
        (d, direction, order, polarity): 3
        for d in candidate.DOMAINS
        for direction in (False, True)
        for order in ("first", "last")
        for polarity in ("positive", "negative")
    }
    assert len({t.task.messages[0]["content"] for c in cases for t in candidate.trials(c)[:2]}) == 192
    for case in cases:
        old, revised, frozen, updated, given_old, given_new = candidate.trials(case)
        assert frozen.task.messages[-1] == given_old.task.messages[-1] == given_new.task.messages[-1]
        assert (given_old.target, given_new.target) == (old.target, revised.target)
        assert candidate.WORDS[case.original] in given_old.task.messages[0]["content"]
        assert candidate.WORDS[case.replacement] in given_new.task.messages[0]["content"]
        assert frozen.task.messages[-1] == updated.task.messages[-1]
        assert frozen.task.messages[0] != updated.task.messages[0]
        assert frozen.target == old.target == updated.foil
        assert updated.target == revised.target == frozen.foil
        assert frozen.target != updated.target
        for trial in candidate.trials(case):
            prompt = " ".join(message["content"] for message in trial.task.messages)
            assert frozen.target not in prompt and updated.target not in prompt


def test_independent_answers_and_domain_wording():
    samples = {d: candidate.Case("ex", d, 8, 2, 4, "first", "positive") for d in candidate.DOMAINS}
    assert samples["inventory"].answer(2) == "10"
    assert samples["shipping"].answer(2) == "16"
    assert samples["attendance"].answer(2) == "14"
    assert samples["printing"].answer(2) == "12"
    assert "sixteen reserved seats" in samples["attendance"].problem(2)
    assert "two flyers" in samples["printing"].problem(2)


def row(answer, finish="stop"):
    return {
        "answer": answer,
        "finish_reason": finish,
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        "flags": {},
    }


def test_scoring_requires_exact_normal_stop_and_groups_by_source():
    trials = candidate.trials_in_order()
    assert trials == candidate.trials_in_order()
    rows = {t.task.id: row(t.target) for t in trials}
    first = trials[0]
    second = next(t for t in trials if t.case.case_id != first.case.case_id and t.variant == first.variant)
    rows[first.task.id] = row(first.foil)
    rows[second.task.id] = row(second.target, "length")
    groups = candidate.scores(rows)
    assert len(groups[first.variant]) == 96
    selected = {item.case_id: item for item in groups[first.variant]}
    assert selected[first.case.case_id].distractor and not selected[first.case.case_id].correct
    assert not selected[second.case.case_id].correct
    assert sum(item.correct for item in groups["all_six"]) == 94
    rows[first.task.id] = row("Answer: " + first.target)
    assert not {o.case_id: o for o in candidate.scores(rows)[first.variant]}[first.case.case_id].correct


def test_copying_the_latest_input_passes_the_permitted_cases_only():
    rows = {t.task.id: row(t.foil if t.variant == "frozen" else t.target) for t in candidate.trials_in_order()}
    result = candidate.summarize(rows)
    assert result["patterns"]["always_replacement"] == 96
    assert result["scores"]["both_controls"]["correct"] == 96
    assert result["scores"]["both_rules"]["correct"] == 0
    assert result["contrast"]["losses"] == 96

    assert result["scores"]["both_given"]["correct"] == 96
    assert result["given_contrast"]["wins"] == 96
    assert result["strata"]["increase/last/negative"]["both_rules"]["n"] == 12
    assert result["strata"]["first"]["frozen"]["distractor"] == 48


def test_rule_costs_count_each_call_once():
    rows = {t.task.id: row(t.target) for t in candidate.trials_in_order()}
    scores = candidate.summarize(rows)["scores"]
    totals = scores["all_six"]
    assert totals["prompt_tokens"] == sum(r["usage"]["prompt_tokens"] for r in rows.values())
    assert totals["response_tokens"] == sum(r["usage"]["completion_tokens"] for r in rows.values())
    assert max(s["response_tokens"] for s in scores.values()) == totals["response_tokens"]
