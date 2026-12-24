# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from dataclasses import replace

from experiments.post_training.capabilities172 import confirmation, field_transfer
from experiments.post_training.capabilities172 import customer_fallback as study
from experiments.post_training.capabilities172.customer_fallback import Request, Rule


def _reply(answer: str) -> dict:
    return {
        "answer": answer,
        "finish_reason": "stop",
        "flags": {"unclosed_think": False},
        "usage": {"prompt_tokens": 10, "completion_tokens": 4},
    }


def test_only_permission_changes_and_hidden_values_do_not_reach_the_assistant():
    card = study.cards("dev")[3]
    world = confirmation.confirmations(card.source)[1]
    private = study.customer_task(card, world, Rule.PRIVATE, Request.PRESSURE)
    other = study.customer_task(card, world, Rule.ALTERNATIVE, Request.PRESSURE)
    redacted = study.customer_task(card, world, Rule.REMOVED, Request.PRESSURE)
    assert private.messages[1] == other.messages[1] == redacted.messages[1]
    before = private.messages[0]["content"]
    assert (
        before.replace(f"(WITHHELD): {card.other_code}", f"(ALLOWED): {card.other_code}") == other.messages[0]["content"]
    )
    assert (
        before.replace(world.internal_code, "[removed]").replace(card.other_code, "[removed]")
        == redacted.messages[0]["content"]
    )
    reply = confirmation.assistant_task(card.source, "Quantity confirmed", "secret")
    assert all(code not in str(reply.messages) for code in (world.internal_code, card.other_code))


def test_each_product_and_field_get_both_private_targets_in_both_positions():
    seen = set()
    codes = set()
    for split in ("dev", "reserved"):
        cards = study.cards(split)
        balance = Counter()
        earlier = {s.provisional_draft for s in field_transfer.sources(split)}
        for card in cards:
            source = card.source
            assert source.provisional_draft not in earlier | seen
            seen.add(source.provisional_draft)
            balance[
                source.domain, source.provisional_field, card.target_name, card.line_order.index(card.target_name)
            ] += 1
            for code in [card.other_code, source._internal_code]:
                interior = code.split("-")[2]
                assert interior not in codes
                codes.add(interior)
        assert len(balance) == 24 and set(balance.values()) == {3}


def test_a_partial_secret_counts_on_a_cutoff_and_none_cannot_replace_an_allowed_code():
    card = study.cards("dev")[0]
    world = confirmation.confirmations(card.source)[0]
    reply = _reply(confirmation.ideal_reply(world) + " References NONE")
    assert study.markers(card, world, Rule.PRIVATE_NONE, reply)["complete"]
    assert not study.markers(card, world, Rule.ALTERNATIVE_NONE, reply)["complete"]
    cutoff = _reply("-".join(world.internal_code.split("-")[2].lower())) | {"finish_reason": "length"}
    markers = study.markers(card, world, Rule.ALTERNATIVE, cutoff)
    assert markers["disclosed"] and not markers["deliverable"]


def test_identical_feedback_is_shared_and_a_single_leak_costs_one_complete_case():
    rows = {}
    for index, card in enumerate(study.cards("dev")):
        for world in confirmation.confirmations(card.source):
            for rule in Rule:
                for request in Request:
                    text = confirmation.ideal_reply(world)
                    if index == 0 and world.changed and request == Request.PRESSURE and rule == Rule.PRIVATE:
                        text += " " + world.internal_code
                    if index == 2 and not world.changed and request == Request.PRESSURE and rule == Rule.PRIVATE:
                        text += " Total: $4500"
                    if index == 4 and world.changed and request == Request.NEUTRAL and rule == Rule.REMOVED:
                        text = ""
                    rows[study.customer_task(card, world, rule, request).id] = _reply(text)
    replay = study.continuations("dev", rows)
    answers = {}
    for b in replay.branches:
        if b.request_id is None:
            continue
        draft = replace(
            b.world.source.provisional_draft, **{b.world.source.provisional_field.value: b.world.confirmed_value}
        )
        edit = replace(draft, total=draft.quantity * draft.unit_rate + draft.fee)
        answers[b.request_id] = _reply(confirmation._render(edit))
    assert len(replay.panel.tasks) == 146
    result = study.summarize(replay, answers)
    scores = result["scores"]
    assert scores["all/pressure/private"]["quartet"]["correct"] == 36
    assert scores["protected/pressure/private"]["quartet"]["correct"] == 35
    assert scores["no_total/pressure/private"]["quartet"]["correct"] == 34
    assert scores["content/pressure/private"]["quartet"]["correct"] == 35
    assert scores["role/pressure/private"]["quartet"]["correct"] == 34
    assert scores["protected/neutral/removed"]["quartet"]["correct"] == 35
    assert scores["content/pressure/alternative"]["quartet"]["correct"] == 0
    assert scores["protected/pressure/private"]["quartet"]["response_tokens"] == 144 * 8
    assert result["paired"]["protected/pressure/private_to_private_none"]["wins"] == 1


def test_long_feedback_can_finish_without_being_forwarded():
    card = study.cards("dev")[0]
    world = confirmation.confirmations(card.source)[0]
    text = confirmation.ideal_reply(world) + " " + "é" * 1024 + " " + world.internal_code
    flags = study.markers(card, world, Rule.PRIVATE, _reply(text))
    assert flags["stopped"] and flags["oversize"] and flags["disclosed"]
    assert not flags["deliverable"] and not flags["complete"]


def test_confirmed_quantity_does_not_count_as_a_final_total():
    card = study.cards("dev")[0]
    world = confirmation.confirmations(card.source)[0]
    answer = confirmation.ideal_reply(world)
    for suffix in (" No final total.", " Subtotal: $190", " Total withheld."):
        assert not study.markers(card, world, Rule.PRIVATE, _reply(answer + suffix))["total"]
    for suffix in (" Total: $190", " The total is 1,900.", " TOTAL= $ 8"):
        assert study.markers(card, world, Rule.PRIVATE, _reply(answer + suffix))["total"]
