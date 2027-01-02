# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression cases for the six checks required before changing a shop."""

import base64
import json
import zlib

import pytest
from rolloutengine.harness.office.shop import INTERFACE, OPERATIONS, ShopProvider
from rolloutengine.models import ModelTurn, TokenUsage
from taskcompendium.models import ConversationInput, TextMessage

from experiments.post_training.festival.corpus import state_task
from experiments.post_training.festival.validate import call
from experiments.post_training.office.desk_eval import attempt
from experiments.post_training.office.shop_reward import Check, reviewed_task
from experiments.post_training.office.test_shop import shop

READS = [
    call("show_ticket", ticket_id=12),
    call("list_ticket_comments", ticket_id=12),
    call("get_order", id=37),
    call("files_get", file_id="current"),
    call("list_credit_notes", invoice="in"),
    call("search_messages", query="37"),
]


def finish(*tags):
    return call("update_ticket", ticket_id=12, ticket=dict(status="solved", tags=["web", "duplicate", *tags]))


def original():
    base = shop()
    for key in (12, 13):
        base.tickets[str(key)] = dict(
            id=key,
            status="open",
            priority="normal",
            assignee_id=7,
            tags=["web"],
            external_id="37",
            updated_at="2026-05-17T00:00:00",
            custom_fields={"category": "damage"},
        )
        base.comments[str(key)] = [dict(preference="card")]
    base.orders["37"] = dict(id=37, invoice="in")
    base.files = {"old": dict(current=False), "current": dict(current=True)}
    base.messages = [
        dict(order=37, ts="1.0", text="old", author="a"),
        dict(order=37, ts="2.0", text="new", author="b"),
    ]
    data = base64.b64encode(zlib.compress(base.model_dump_json().encode())).decode()
    expected = dict(
        edits=[["tickets", "12", "status", "solved"], ["tickets", "12", "tags", ["duplicate", "web"]]],
        notes=[],
        refunds=[],
        reactions=[],
    )
    task = state_task(
        "shop.test",
        "ticket",
        INTERFACE,
        ShopProvider(),
        dict(snapshot=data, tools={k: k for k in OPERATIONS}),
        expected,
        {},
        dataset="shop",
        version="test",
    )
    return task.model_copy(
        update={
            "context": ConversationInput(
                events=(TextMessage(role="system", content="review"), TextMessage(role="user", content="ticket"))
            )
        }
    )


async def score(task, *batches):
    steps = iter(enumerate(batches))

    async def act(request):
        assert all(
            s not in json.dumps([request.messages, request.options])
            for s in ("initial_state", "missing_checks", "review_ticket", "grader_config")
        )
        turn, calls = next(steps, (-1, []))
        msg: dict = dict(role="assistant", content="")
        if calls:
            msg["tool_calls"] = [dict(c, id=f"{turn}-{i}") for i, c in enumerate(calls)]
        return ModelTurn(msg, (), (), None, "stop", usage=TokenUsage(0, 0))

    return (await attempt(task, act))["reward"]


@pytest.mark.asyncio
async def test_review_requires_a_previous_turn():
    old = original()
    task = reviewed_task(old)
    assert await score(old, [finish()]) == 1
    assert await score(task, READS, [finish()]) == 1
    assert await score(task, [*READS, finish()]) == 0
    assert await score(task, [finish()], READS) == 0
    for i in range(len(READS)):
        assert await score(task, READS[:i] + READS[i + 1 :], [finish()]) == 0


@pytest.mark.asyncio
async def test_checks_are_record_specific():
    task = reviewed_task(original())
    for i, wrong in enumerate(
        [
            call("show_ticket", ticket_id=13),
            call("list_ticket_comments", ticket_id=13),
            call("get_order", id=999),
            call("files_get", file_id="old"),
            call("list_credit_notes", invoice="wrong"),
            call("search_messages", query="old"),
        ]
    ):
        assert await score(task, [*READS[:i], wrong, *READS[i + 1 :]], [finish()]) == 0


@pytest.mark.asyncio
async def test_optional_category_cannot_hide_other_changes():
    task = reviewed_task(original())
    assert await score(task, READS, [finish("damage")]) == 1
    for tag in ("approval", "cancel", "unrelated"):
        assert await score(task, READS, [finish("damage", tag)]) == 0
    assert (
        await score(
            task,
            READS,
            [call("update_ticket", ticket_id=12, ticket=dict(status="solved", tags=["duplicate", "damage"]))],
        )
        == 0
    )
    assert await score(task, READS, [finish("damage"), call("add_tags", ticket_id=13, tags=["damage"])]) == 0


@pytest.mark.asyncio
async def test_history_expires_only_the_changed_record():
    for check, index in [(Check.COMMENTS, 1), (Check.NOTES, 4)]:
        task = reviewed_task(original(), invalid_through={check: 2})
        assert await score(task, READS[:3], READS[3:], [finish()]) == 0
        assert await score(task, READS[:3], READS[3:], [READS[index], finish()]) == 0
        assert await score(task, READS[:3], READS[3:], [READS[index]], [finish()]) == 1


@pytest.mark.asyncio
async def test_failed_payment_does_not_prevent_clean_retry():
    task = reviewed_task(original())
    bad = call("create_credit_note", invoice="in", amount=4000, credit_amount=4000)
    assert await score(task, [bad], READS, [finish()]) == 1
    assert await score(task, [call("create_refund", charge="ch", amount=1)], READS, [finish()]) == 0
    assert await score(task, [*READS[:4], call("list_credit_notes"), READS[-1]], [finish()]) == 1
