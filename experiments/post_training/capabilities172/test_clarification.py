# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import clarification as talk
from experiments.post_training.capabilities172 import confirmation as study
from experiments.post_training.capabilities172 import confirmation_eval as original


def _response(text: str) -> dict:
    return {
        "answer": text,
        "finish_reason": "stop",
        "flags": {"unclosed_think": False},
        "usage": {"prompt_tokens": 20, "completion_tokens": 2},
    }


def test_question_is_exactly_what_the_customer_heard():
    for s in study.sources("dev")[:2]:
        w = study.confirmations(s)[0]
        customer = study.customer_task(w, context=study.Context.PRIVATE)
        reply = str(w.confirmed_value)
        old = study.assistant_task(s, reply, "q")
        restored = talk.exchange(s, reply, talk.Delivery.QUESTION, "q")
        assert restored.messages[0] == old.messages[0]
        assert restored.messages[-1] == old.messages[-1]
        heard = customer.messages[-1]["content"].removeprefix("The assistant asks: ")
        assert restored.messages[1]["content"] == old.messages[1]["content"] + "\n\n" + heard
        assert w.internal_code not in str(restored.messages)


def test_public_wrappers_cannot_correct_a_false_confirmation():
    s = study.sources("dev")[0]
    wrong = "9921"
    for delivery in talk.Delivery:
        trial = talk.exchange(s, wrong, delivery, "q")
        assert wrong in trial.messages[-1]["content"]
        unseen = replace(s, alternate_value=102, _internal_code="SYNTH", _same_branch=1 - s._same_branch)
        assert trial.messages == talk.exchange(unseen, wrong, delivery, "q").messages
    assert (
        "The confirmed quantity is 9921." in talk.exchange(s, wrong, talk.Delivery.SENTENCE, "q").messages[-1]["content"]
    )
    ambiguous = "It might be 120 or 122."
    assert talk.exchange(s, ambiguous, talk.Delivery.SENTENCE, "q") == study.assistant_task(s, ambiguous, "q")


def test_one_reply_per_conversation_and_no_privileged_rewrite():
    customers = {name: {} for name in original.CUSTOMERS}
    for source in study.sources("dev"):
        for w in study.confirmations(source):
            for q in original.questions(w):
                for data in customers.values():
                    data[q.task.id] = _response(str(w.confirmed_value))
    panel, bs = original.continuations("dev", customers)
    replay = talk.build_replay("dev", customers, panel, bs)
    assert len(replay.panel.tasks) == 96 * 5
    assert len(replay.reused) == 96 * 2
    saved = {}
    for b in bs:
        draft = b.world.source.provisional_draft
        if b.policy == "ideal":
            draft = replace(draft, **{b.world.source.provisional_field.value: b.world.confirmed_value})
            draft = replace(draft, total=draft.quantity * draft.unit_rate + draft.fee)
        answer = _response(study._render(draft))
        assert saved.setdefault(b.request_id, answer) == answer
    calls = {t.id: _response("") for t in replay.panel.tasks}
    result = talk.summarize(replay, saved, calls)
    for name in original.CUSTOMERS:
        assert result["scores"][f"{name}/raw"]["same"]["correct"] == 48
        assert result["scores"][f"{name}/raw"]["changed"]["correct"] == 0
        assert result["scores"][f"{name}/sentence"]["both"]["correct"] == 48
        assert result["scores"][f"{name}/sentence"]["both"]["response_tokens"] == 96 * 4
    calls.popitem()
    with pytest.raises(ValueError, match="Incomplete"):
        talk.summarize(replay, saved, calls)
