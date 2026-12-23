# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the information boundary, strict grade and cost of a two-call solver."""

import asyncio
from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import invoice, packing, planning, single_request, state_eval, state_tasks
from experiments.post_training.capabilities172 import transfer_client as client


def _reply(value: str, tokens: int = 11, finish: str = "stop") -> dict:
    return {
        "answer": value,
        "finish_reason": finish,
        "usage": {"prompt_tokens": 17, "completion_tokens": tokens},
        "flags": {},
    }


def test_controls_preserve_the_replayed_problem():
    c = packing.generate(8035, 2, "probe-")[0]
    previous = {t.variant: t.task.messages for t in single_request.trials(c)}
    clean = {t.variant: t.task.messages for t in planning.trials(c)}
    for trial in state_tasks.library_trials(c):
        r = trial.request
        assert r.initial("single").messages == previous[r.rule + "_plan"]
        assert r.initial("select").messages == previous[r.rule + "_budget"]
        assert r.followup("clean", str(c.budget)).messages == clean["direct"]
        assert r.followup("clean", str(c.revised_budget)).messages == clean["revised"]


def test_real_wrong_selection_and_invalid_quantity():
    case = invoice.cases(8035, 2)[0]
    keep, update = state_tasks.invoice_trials(case)
    req = keep.request
    changed = str(case.revised_quantity)
    picks = {
        req.initial("select").id: _reply(changed),
        update.request.initial("select").id: _reply(changed, 1024, "length"),
    }
    clean, retain = state_tasks.contingent_panels([req, update.request], picks)
    (clean_call,) = clean.tasks
    (hint,) = retain.tasks
    assert clean_call.messages == (
        {"role": "user", "content": case.facts(case.revised_quantity) + "\n" + state_tasks.ORDER_ASK},
    )
    assert req.facts in hint.messages[-1]["content"]
    assert hint.messages[0] == req.initial("single").messages[0]
    assert f"selected {changed} " in hint.messages[-1]["content"]
    picks[req.initial("select").id] = _reply(changed + " posters")
    assert state_tasks.contingent_panels([req, update.request], picks) == []


def test_conditional_cost_and_end_to_end_score():
    c = packing.generate(8035, 2, "probe-")[0]
    keep, change = state_tasks.library_trials(c)
    r = keep.request
    data = {
        r.initial("select").id: _reply(change.amount, 901),
        r.initial("single").id: _reply(keep.target[::-1]),
        r.initial("inline").id: _reply(change.amount + "|" + keep.target),
        r.resolved("control", keep.amount).id: _reply(keep.target),
        r.followup("clean", change.amount).id: _reply(change.target, 145),
        r.followup("retain", change.amount).id: _reply(keep.target, 254),
    }
    scores = state_eval.outcomes(keep, data)
    assert not scores["single"].correct and scores["single_unordered"].correct
    assert not scores["inline"].correct and scores["inline_answer"].correct
    assert scores["select"].distractor and scores["clean"].distractor
    assert scores["retain"].correct and not scores["retain_consistent"].correct
    assert scores["clean"].response_tokens == 1046 and scores["clean"].prompt_tokens == 34
    assert scores["retain"].response_tokens == 1155
    data[r.initial("select").id] = _reply(change.amount, 1024, "length")
    scores = state_eval.outcomes(keep, data)
    assert scores["retain"].response_tokens == 1024 and not scores["retain"].correct
    assert scores["clean"].finish == "length" and not scores["clean"].correct
    with pytest.raises(ValueError, match="Missing outcomes"):
        state_eval.describe([keep], data)
    ungraded = replace(keep, target="DO_NOT_DISCLOSE", foil="DO_NOT_DISCLOSE")
    assert state_tasks.control_panel([keep]) == state_tasks.control_panel([ungraded])


def test_rescoring_rejects_a_second_call_for_another_amount(tmp_path):
    c = invoice.cases(8035, 2)[0]
    keep, update = state_tasks.invoice_trials(c)
    r = keep.request
    selection = {r.initial("select").id: _reply(update.amount)}
    plan = state_tasks.contingent_panels([r], selection)
    model = client.Binding.released_base()

    async def transport(route, body):
        if route == "/models":
            return {"data": [{"id": model.api_model}]}
        return {
            "choices": [{"message": {"content": update.target}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 151, "completion_tokens": 84},
        }

    for p in plan:
        asyncio.run(client.run(p.tasks, model, p.budget, "server", tmp_path / f"{p.name}.jsonl", transport))
    rows = state_eval.collect_or_load(tmp_path, plan, model, "server", 1, "report")
    assert rows[r.followup("clean", update.amount).id]["answer"] == update.target
    selection[r.initial("select").id] = _reply(keep.amount)
    altered = state_tasks.contingent_panels([r], selection)
    with pytest.raises(ValueError, match="mismatched transfer"):
        state_eval.collect_or_load(tmp_path, altered, model, "server", 1, "report")
