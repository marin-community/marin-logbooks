# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Orders with warehouse, parcel, support and payment records."""

from random import Random

from .contracts import Add, Case, Increase, Input, Record, assignee, edit, serial


def records(rng: Random, case: Case) -> dict[str, Record]:
    sku, unit, variant = rng.choice(
        [
            ("Linen jacket", 145, "navy"),
            ("Trail backpack", 89, "green"),
            ("Reading lamp", 73, "brass"),
            ("Ceramic bowl set", 56, "blue"),
        ]
    )
    town, street, store = rng.choice(
        [
            ("Oakland", "38 Laurel Lane", "Bay Street"),
            ("Madison", "17 North Square", "Lake Market"),
            ("Denver", "45 Fern Road", "Park Mall"),
            ("Portland", "512 Alder Ave", "Union Center"),
        ]
    )
    return {
        "warehouse": dict(
            product=sku,
            finish=variant,
            sku=serial(rng, "SKU"),
            quantity=1,
            stage="allocated",
            packing=[],
            pick_bin=serial(rng, "A"),
            inspector="",
            replacements=2,
            fulfillment="standard",
            pickup_store=store,
        ),
        "delivery": dict(
            carrier="Oriole",
            tracking=serial(rng, "TRK"),
            address=f"{street}, {town}",
            speed="ground",
            status="label created",
            signature="none",
            notes=[],
            recipient=case.contact,
            notification=case.contact,
            alternate_address=f"{rng.randint(5,99)} Linden St, {town}",
        ),
        "support": dict(
            ticket=serial(rng, "T"),
            customer=case.contact,
            topic=case.subject,
            opened=case.date,
            owner=case.directory["coordinator"],
            priority="normal",
            status="open",
            watchers=[],
            channel="chat",
            history=["Chat opened", "Order linked"],
            tracking_reference="",
        ),
        "billing": dict(
            invoice=serial(rng, "INV"),
            payment="paid",
            payment_method="card",
            items_usd=unit,
            freight_usd=12,
            card_refund_usd=0,
            store_credit_usd=0,
            bill_to=case.contact,
            receipt="pending",
            flags=[],
        ),
    }


APPS = {
    "warehouse": (
        edit("add_gift_wrap", packing=Add("gift wrap")),
        edit("use_recycled_packaging", packing=Add("recycled packaging")),
        edit("add_protective_padding", packing=Add("protective padding")),
        edit("omit_packing_slip", packing=Add("no packing slip")),
        edit("assign_quality_inspection", inspector=assignee("specialist")),
        edit("prioritize_picking", fulfillment="rush"),
        edit("hold_for_collection", stage="store pickup"),
        edit("release_stock", stage="released", pick_bin=""),
        edit("pick_replacement", stage="replacement picked", replacements=1),
        edit(
            "seal_replacement", {"stage": "replacement picked"}, stage="replacement sealed", packing=Add("tamper seal")
        ),
    ),
    "delivery": (
        edit("require_signature", signature="adult"),
        edit("expedite_delivery", speed="overnight"),
        edit("use_alternate_address", address=Input("alternate_address")),
        edit("add_fragile_label", notes=Add("fragile")),
        edit("notify_delivery_coordinator", notification=assignee("coordinator")),
        edit("request_weekend_delivery", notes=Add("weekend delivery")),
        edit("void_shipping_label", status="void"),
        edit(
            "arrange_store_pickup",
            {"warehouse.stage": "store pickup", "status": "void"},
            address=Input("warehouse.pickup_store"),
            status="collection scheduled",
        ),
        edit("ship_replacement", {"warehouse.stage": "replacement sealed"}, status="replacement dispatched"),
    ),
    "support": (
        edit("escalate_ticket", priority="urgent", history=Add("Escalated")),
        edit("assign_support_specialist", owner=assignee("specialist")),
        edit("add_support_watcher", watchers=Add(assignee("manager"))),
        edit("switch_to_email", channel="email"),
        edit("await_customer_reply", status="waiting for customer"),
        edit("attach_tracking", tracking_reference=Input("delivery.tracking")),
        edit("resolve_ticket", status="resolved", history=Add("Resolution recorded")),
        edit("close_ticket", {"status": "resolved"}, status="closed", history=Add("Closed")),
        edit(
            "file_damage_claim",
            {"delivery.status": "replacement dispatched"},
            status="claim filed",
            tracking_reference=Input("delivery.tracking"),
        ),
    ),
    "billing": (
        edit("refund_shipping", card_refund_usd=Increase("freight_usd"), freight_usd=0),
        edit("credit_shipping", store_credit_usd=Increase("freight_usd"), freight_usd=0),
        edit("email_receipt", receipt="emailed"),
        edit("print_receipt", receipt="printed"),
        edit("request_invoice_review", flags=Add("manual invoice review")),
        edit("issue_gift_receipt", receipt="gift"),
        edit("refund_items", card_refund_usd=Increase("items_usd"), items_usd=0, payment="items refunded"),
        edit("issue_store_credit", store_credit_usd=Increase("items_usd"), items_usd=0, payment="items credited"),
    ),
}

PLANS = {
    "shipping_preferences": (
        (
            "add_gift_wrap use_recycled_packaging add_protective_padding omit_packing_slip "
            "assign_quality_inspection prioritize_picking"
        ),
        "require_signature expedite_delivery use_alternate_address add_fragile_label request_weekend_delivery",
        (
            "escalate_ticket assign_support_specialist add_support_watcher switch_to_email await_customer_reply "
            "attach_tracking"
        ),
        "refund_shipping credit_shipping email_receipt request_invoice_review",
    ),
    "gift_order": (
        "add_gift_wrap+omit_packing_slip add_gift_wrap+add_protective_padding use_recycled_packaging+omit_packing_slip",
        "use_alternate_address use_alternate_address+require_signature expedite_delivery",
        "attach_tracking switch_to_email assign_support_specialist",
        "issue_gift_receipt issue_gift_receipt+credit_shipping",
    ),
    "delivery_damage": (
        (
            "pick_replacement+seal_replacement pick_replacement+seal_replacement+add_protective_padding "
            "pick_replacement+seal_replacement+assign_quality_inspection"
        ),
        "ship_replacement ship_replacement+require_signature ship_replacement+expedite_delivery",
        "file_damage_claim file_damage_claim+escalate_ticket file_damage_claim+assign_support_specialist",
        "refund_shipping credit_shipping request_invoice_review",
    ),
    "cancel_order": (
        "release_stock",
        "void_shipping_label",
        "resolve_ticket resolve_ticket+close_ticket switch_to_email+resolve_ticket",
        "refund_items+refund_shipping issue_store_credit+credit_shipping refund_items issue_store_credit",
    ),
    "store_collection": (
        "hold_for_collection hold_for_collection+add_gift_wrap prioritize_picking+hold_for_collection",
        "void_shipping_label+arrange_store_pickup",
        "resolve_ticket+close_ticket switch_to_email await_customer_reply",
        "refund_shipping credit_shipping print_receipt",
    ),
}
