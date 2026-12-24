# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import booking_history as history
from experiments.post_training.capabilities172 import estimate_eval as study
from experiments.post_training.capabilities172 import estimate_owner as owner
from experiments.post_training.capabilities172 import paired_owner, price_eval, repair_eval


def _reply(visible: str, n: int) -> dict:
    return dict(
        answer=visible,
        finish_reason="stop",
        flags={"unclosed_think": False},
        usage={"completion_tokens": n, "prompt_tokens": 33},
    )


def _trace(price: history.OpeningPrice) -> study.Trace:
    case = history.cases("dev", price)[0]
    task = case.tasks["stated"]
    expected = json.dumps(task.answer)
    wrong = json.dumps({**task.answer, "total": 0})
    draft = expected if price == history.OpeningPrice.SAME else wrong
    start = repair_eval.Draft(case.identifier, case.family, price, "stated", task, draft, history.score(task, draft))
    continuations = {
        cue: _reply(expected if cue in (repair_eval.Cue.RATE, repair_eval.Cue.VERDICT) else wrong, 23)
        for cue in repair_eval.Cue
    }
    return study.Trace(start, continuations)


def test_acceptance_preserves_the_draft_and_charges_no_assistant_tokens():
    group = [_trace(p) for p in price_eval.PRICES]
    rows = {}
    for trace in group:
        for order in (0, 1):
            d = trace.draft
            task = owner.task(d, order)
            intended = "Accept the estimate" if d.score.correct else "which price per unit"
            letter = next(line[0] for line in task.messages[-1]["content"].splitlines() if intended in line)
            rows[task.id] = _reply(letter if not order else "invalid", 11)
    report = study.score_group(group, rows)
    good = report["details"]["menu"]
    assert good["repaired"] == 2 and good["damaged"] == 0
    assert good["assistant_tokens"] == 46 and good["owner_tokens"] == 33 and good["prompt_tokens"] == 165
    assert report["scores"]["menu"]["correct"] == 1
    assert report["scores"]["both"]["correct"] == 0
    assert report["details"]["reverse"]["valid_request"] == 0
    assert report["details"]["reverse"]["assistant_tokens"] == 0
    assert report["expected"]["menu"] == {"matched": 1.0, "uniform": 0.03125}
    assert report["changes"]["retry_to_menu"]["wins"] == 1
    assert report["changes"]["rate_to_reverse"]["losses"] == 1
    with pytest.raises(ValueError, match="three starting prices"):
        study.score_group(group[:-1], rows)


def test_replay_never_promotes_a_truncated_or_unclosed_reply():
    trace = _trace(history.OpeningPrice.LOWER)
    assert trace.select("rate").correct
    prior = trace.continuations[repair_eval.Cue.RATE]
    prior["finish_reason"] = "length"
    out = trace.select("rate")
    assert not out.correct and out.finish == "length" and out.assistant_tokens == 23
    prior["finish_reason"] = "stop"
    prior["flags"]["unclosed_think"] = True
    assert not trace.select("rate").correct


def test_paired_owner_tracks_the_answer_instead_of_the_assistant():
    base = [_trace(p) for p in price_eval.PRICES]
    alt = []
    rows = {}
    for t in base:
        d = t.draft
        alternate = json.dumps({**d.task.answer, "total": 0} if d.score.correct else d.task.answer)
        other = replace(d, answer=alternate, score=history.score(d.task, alternate))
        alt.append(study.Trace(other, t.continuations))
        for draft in (d, other):
            for order in (0, 1):
                task = owner.task(draft, order)
                action = "Accept the estimate" if draft.score.correct != bool(order) else "which price per unit"
                letter = next(line[0] for line in task.messages[-1]["content"].splitlines() if action in line)
                rows[task.id] = _reply(letter, 10)
    result = paired_owner.compare(base, alt, rows)
    assert result["distinguished_both"] == {"stated": 0}
    menu = result["by_menu"]["stated/menu"]
    assert menu["histories"] == 3 and menu["bookings"] == 1
    assert menu["by_source"] == {"base": {"distinguished": 1}, "format": {"distinguished": 2}}
    assert menu["interval_95"] == [1, 1]
    assert result["by_menu"]["stated/reverse"]["paired"] == {"reversed": 3}
    with pytest.raises(ValueError, match="aligned"):
        paired_owner.compare(base, alt[::-1], rows)
