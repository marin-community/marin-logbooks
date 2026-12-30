# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local Stripe subset for paid or open USD invoices with a single captured charge."""

from typing import Annotated, Literal

from pydantic import Field

from .desk_api import ApiError, Body, Store, retrieve, route

Cents = Annotated[int, Field(ge=0, le=99_999_999)]
Positive = Annotated[int, Field(gt=0, le=99_999_999)]
RefundReason = Literal["duplicate", "requested_by_customer", "fraudulent"]
CreditReason = Literal["duplicate", "fraudulent", "order_change", "product_unsatisfactory"]


class CreditLine(Body):
    type: Literal["invoice_line_item"]
    invoice_line_item: str
    amount: Positive | None = None
    quantity: Positive | None = None


def listing(rows: list[dict]) -> dict:
    return {"object": "list", "data": rows, "has_more": False}


@route("GET", "/v1/invoices", "GetInvoices")
def list_invoices(store: Store, customer: str | None = None, status: Literal["open", "paid"] | None = None):
    return listing(
        [
            i
            for i in store.invoices.values()
            if (customer is None or i["customer"] == customer) and (status is None or i["status"] == status)
        ]
    )


@route("GET", "/v1/invoices/{invoice}", "GetInvoicesInvoice")
def retrieve_invoice(store: Store, invoice: str):
    return retrieve(store.invoices, invoice)


@route("GET", "/v1/customers/{customer}", "GetCustomersCustomer")
def retrieve_customer(store: Store, customer: str):
    return retrieve(store.customers, customer)


@route("GET", "/v1/charges/{charge}", "GetChargesCharge")
def retrieve_charge(store: Store, charge: str):
    return retrieve(store.charges, charge)


@route("GET", "/v1/refunds", "GetRefunds")
def list_refunds(store: Store, charge: str | None = None):
    return listing([r for r in store.refunds if charge is None or r["charge"] == charge])


@route("GET", "/v1/credit_notes", "GetCreditNotes")
def list_credit_notes(store: Store, invoice: str | None = None):
    return listing([n for n in store.credit_notes if invoice is None or n["invoice"] == invoice])


def refundable(store: Store, charge: dict) -> int:
    notes = [n for n in store.credit_notes if n["invoice"] == charge["metadata"]["invoice"]]
    return charge["amount"] - charge["amount_refunded"] - sum(n["credit_amount"] for n in notes)


def refund(store: Store, charge: dict, amount: int, reason: RefundReason | None) -> dict:
    if not 0 < amount <= refundable(store, charge):
        raise ApiError("amount_exceeds_refundable_balance")
    row = dict(
        id=f"re_{len(store.refunds)+1}",
        object="refund",
        amount=amount,
        charge=charge["id"],
        currency="usd",
        status="succeeded",
        reason=reason,
    )
    charge["amount_refunded"] += amount
    charge["refunded"] = charge["amount_refunded"] == charge["amount"]
    store.refunds.append(row)
    return row


@route("POST", "/v1/refunds", "PostRefunds")
def create_refund(store: Store, charge: str, amount: Positive | None = None, reason: RefundReason | None = None):
    payment = retrieve(store.charges, charge)
    return refund(store, payment, refundable(store, payment) if amount is None else amount, reason)


def line_amounts(store: Store, bill: dict, lines: list[CreditLine]) -> list[dict]:
    items = {item["id"]: item for item in bill["lines"]["data"]}
    rows = []
    for line in lines:
        item = retrieve(items, line.invoice_line_item)
        if (line.amount is None) == (line.quantity is None):
            raise ApiError("specify_line_amount_or_quantity")
        prior = [l for note in store.credit_notes if note["invoice"] == bill["id"] for l in note["lines"]["data"]]
        used = sum(l["amount"] for l in prior + rows if l["invoice_line_item"] == item["id"])
        # Fixtures have integral tax-inclusive net unit prices.
        total = (
            item["amount"] - sum(d["amount"] for d in item["discount_amounts"]) + sum(t["amount"] for t in item["taxes"])
        )
        value = line.amount
        if line.quantity is not None:
            value = line.quantity * (total // item["quantity"])
        if value is None or used + value > total:
            raise ApiError("line_credit_exceeds_remaining")
        rows.append(dict(invoice_line_item=item["id"], amount=value, quantity=line.quantity))
    return rows


@route("GET", "/v1/credit_notes/preview", "GetCreditNotesPreview")
def preview_credit_note(
    store: Store,
    invoice: str,
    amount: Positive | None = None,
    lines: list[CreditLine] | None = None,
    credit_amount: Cents = 0,
    refund_amount: Cents = 0,
    reason: CreditReason | None = None,
):
    bill = retrieve(store.invoices, invoice)
    if (amount is None) == (lines is None) or lines == []:
        raise ApiError("specify_amount_or_lines")
    details = line_amounts(store, bill, lines or [])
    total = amount if amount is not None else sum(r["amount"] for r in details)
    pre = min(total, bill["amount_remaining"])
    post = total - pre
    if credit_amount + refund_amount != post:
        raise ApiError("allocation_must_equal_post_payment_amount")
    if post > refundable(store, retrieve(store.charges, bill["metadata"]["charge"])):
        raise ApiError("amount_exceeds_creditable_balance")
    return dict(
        object="credit_note",
        invoice=invoice,
        customer=bill["customer"],
        currency="usd",
        amount=total,
        pre_payment_amount=pre,
        post_payment_amount=post,
        credit_amount=credit_amount,
        lines=listing(details),
        refunds=[],
        reason=reason,
    )


@route("POST", "/v1/credit_notes", "PostCreditNotes")
def create_credit_note(
    store: Store,
    invoice: str,
    amount: Positive | None = None,
    lines: list[CreditLine] | None = None,
    credit_amount: Cents = 0,
    refund_amount: Cents = 0,
    reason: CreditReason | None = None,
):
    note = preview_credit_note(store, invoice, amount, lines, credit_amount, refund_amount, reason)
    bill = store.invoices[invoice]
    if refund_amount:
        payment = store.charges[bill["metadata"]["charge"]]
        item = refund(store, payment, refund_amount, None)
        note["refunds"].append({"refund": item["id"], "amount_refunded": refund_amount})
    if credit_amount:
        account = store.customers[bill["customer"]]
        account["balance"] -= credit_amount
        transaction = f"cbtxn_{len(store.balance_transactions)+1}"
        note["customer_balance_transaction"] = transaction
        store.balance_transactions.append(
            dict(
                id=transaction,
                customer=bill["customer"],
                type="credit_note",
                currency="usd",
                amount=-credit_amount,
                ending_balance=account["balance"],
                credit_note=f"cn_{len(store.credit_notes)+1}",
            )
        )
    bill["amount_remaining"] -= note["pre_payment_amount"]
    bill["amount_due"] -= note["pre_payment_amount"]
    bill["pre_payment_credit_notes_amount"] += note["pre_payment_amount"]
    bill["post_payment_credit_notes_amount"] += note["post_payment_amount"]
    if bill["amount_remaining"] == 0:
        bill["status"] = "paid"
    note.update(id=f"cn_{len(store.credit_notes)+1}", status="issued")
    store.credit_notes.append(note)
    return note


@route("GET", "/v1/customers/{customer}/balance_transactions", "GetCustomersCustomerBalanceTransactions")
def list_balance_transactions(store: Store, customer: str):
    retrieve(store.customers, customer)
    return listing([t for t in store.balance_transactions if t["customer"] == customer])
