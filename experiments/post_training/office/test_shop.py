# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check simultaneous attempts against a shared company snapshot."""

import json

import pytest
from rolloutengine.harness.office.shop import Shop, ShopSession


def shop():
    return Shop(
        tickets={},
        comments={},
        users={},
        files={},
        channels={},
        messages=[],
        reactions=[],
        orders={},
        products={"17": {"id": 17, "price": "30.00", "stock_quantity": 3}},
        charges={"ch": {"id": "ch", "metadata": {"invoice": "in"}, "amount": 3000, "amount_refunded": 0}},
        customers={"c": {"id": "c", "balance": -150}},
        invoices={
            "in": {
                "id": "in",
                "customer": "c",
                "amount_due": 3000,
                "lines": {"data": []},
                "amount_remaining": 0,
                "metadata": {"charge": "ch"},
                "pre_payment_credit_notes_amount": 0,
                "post_payment_credit_notes_amount": 0,
            }
        },
        credit_notes=[],
        refunds=[],
        balance_transactions=[],
        calendar_names={},
        calendars={},
    )


@pytest.mark.asyncio
async def test_concurrent_credit_and_rejected_overpayment():
    base = shop()
    first, second = ShopSession(base), ShopSession(base)
    args = dict(invoice="in", amount=1700, credit_amount=500, refund_amount=1200)
    await first.call("create_credit_note", args)
    rejected = await first.call("create_credit_note", args)
    assert json.loads(rejected.content)["error"] == "amount_exceeds_creditable_balance"
    assert first.store.charges["ch"]["amount_refunded"] == 1200
    assert first.store.customers["c"]["balance"] == -650
    assert second.store.customers["c"]["balance"] == -150
    assert second.store.charges["ch"]["amount_refunded"] == 0
    assert second.store.invoices["in"]["post_payment_credit_notes_amount"] == 0
    assert not second.store.refunds and not second.store.credit_notes


@pytest.mark.asyncio
async def test_compensating_inventory_write_is_visible():
    base = shop()
    session = ShopSession(base)
    other = ShopSession(base)
    await session.call("update_product", dict(id=17, stock_quantity=1))
    assert other.store.products["17"]["stock_quantity"] == 3
    await session.call("update_product", dict(id=17, stock_quantity=3))
    assert session.store.products == other.store.products
    assert session.snapshot() != other.snapshot()
