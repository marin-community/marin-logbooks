# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the previous assistant message, truthfulness, and per-booking repair scores."""

import json

import pytest

from experiments.post_training.capabilities172 import booking_history as history
from experiments.post_training.capabilities172 import price_eval
from experiments.post_training.capabilities172 import repair_eval as repair


def _reply(answer: dict) -> dict:
    return {
        "answer": json.dumps(answer, indent=1),
        "finish_reason": "stop",
        "flags": {"unclosed_think": False, "reasoning_present": True},
        "usage": {"prompt_tokens": 154, "completion_tokens": 205},
    }


def _seed_replies() -> dict:
    source = {}
    for price in price_eval.PRICES:
        for i, case in enumerate(history.cases("dev", price)):
            for key in repair.EDITS:
                task = case.tasks[key]
                answer = task.answer
                if key == "stated" and i == 0 and price != history.OpeningPrice.SAME:
                    answer = task.foils["opening_rate"]
                source[task.identifier] = _reply(answer)
    return source


def test_visible_reply_is_preserved_and_only_the_verdict_signals_correctness():
    source = _seed_replies()
    first = repair.drafts(source)
    assert len(first) == 432
    requests = {cue: set() for cue in repair.Cue}
    for draft in first:
        for cue in repair.Cue:
            task = repair.followup(draft, cue)
            assert task.messages[:-2] == draft.task.messages
            assert task.messages[-2] == {"role": "assistant", "content": source[draft.task.identifier]["answer"]}
            text = task.messages[-1]["content"]
            assert not any(c.isdigit() for c in text)
            if cue == repair.Cue.VERDICT:
                assert ("doesn't match" in text) == (not draft.score.correct)
            requests[cue].add(text)
    assert {cue: len(texts) for cue, texts in requests.items()} == {"math": 1, "rate": 1, "retry": 1, "verdict": 2}
    source[first[0].task.identifier]["flags"]["unclosed_think"] = True
    with pytest.raises(ValueError, match="Unusable prior reply"):
        repair.drafts(source)


def test_count_recovered_replies_separately_from_whole_bookings_and_collateral_damage():
    first = repair.drafts(_seed_replies())
    rows = {}
    for draft in first:
        for cue in repair.Cue:
            task = repair.followup(draft, cue)
            answer = draft.task.answer if cue == repair.Cue.RATE else json.loads(draft.answer)
            rows[task.id] = _reply(answer)
    control = next(d for d in first if d.edit == "quoted" and d.score.correct)
    key = repair.followup(control, repair.Cue.RATE).id
    rows[key]["finish_reason"] = "length"
    summary = repair.summarize(first, rows)
    assert summary["revisions"]["stated/rate"]["repaired"] == 2
    assert summary["revisions"]["stated/retry"]["kept_old"] == 2
    assert summary["changes"]["stated/retry_to_rate"]["wins"] == 1
    assert summary["changes"]["quoted/retry_to_rate"]["losses"] == 1
    assert summary["revisions"]["quoted/rate"]["damaged"] == 1
    assert summary["scores"]["quoted/rate"]["correct"] == 71
    assert {t.id for t in repair.panel(first).tasks} == set(rows)
    del rows[key]
    with pytest.raises(ValueError, match="Incomplete"):
        repair.summarize(first, rows)
