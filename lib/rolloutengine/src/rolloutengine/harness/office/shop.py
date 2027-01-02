# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ticketing, commerce, accounting, communications and documents in one shop."""

import base64
import json
import zlib
from decimal import Decimal
from enum import StrEnum
from functools import lru_cache, partial
from typing import Annotated, Literal

from pydantic import BaseModel, Field, JsonValue, ValidationError
from taskcompendium.models import FunctionDefinition, ProviderRequirement, StateSubmission

from rolloutengine.harness.shell import StateToolProvider, ToolCallResult, ToolContext, TurnAwareSession

from . import payments, support
from .desk_api import ROUTES, ApiError, Endpoint, Store, retrieve, route

INTERFACE = "shop/v1"
PAGE_SIZE = 5
Page = Annotated[int, Field(ge=1, le=10000)]
OrderStatus = Literal["cancelled", "refunded", "on-hold", "processing", "completed"]
OPERATIONS: dict[str, Endpoint] = {
    key: ROUTES[key]
    for key in (
        "show_ticket",
        "list_ticket_comments",
        "retrieve_invoice",
        "retrieve_charge",
        "retrieve_customer",
        "list_refunds",
        "list_credit_notes",
        "preview_credit_note",
        "create_refund",
        payments.create_credit_note.__name__,
    )
}
endpoint = partial(route, table=OPERATIONS)


class Shop(Store):
    orders: dict[str, dict]
    products: dict[str, dict]
    files: dict[str, dict]
    messages: list[dict]
    channels: dict[str, dict]
    reactions: list[dict]


def page_of(rows: list, page: int, name: str) -> dict:
    start = (page - 1) * PAGE_SIZE
    return {
        name: rows[start : start + PAGE_SIZE],
        "count": len(rows),
        "next_page": page + 1 if start + PAGE_SIZE < len(rows) else None,
    }


@endpoint("GET", "/api/v2/search", "Search")
def search_tickets(store: Shop, query: str, page: Page = 1):
    results = [
        t
        for t in reversed(store.tickets.values())
        if query.casefold()
        in " ".join(
            [t["subject"], t["description"], t["external_id"], store.users[str(t["requester_id"])]["name"]]
        ).casefold()
    ]
    return page_of(results, page, "results")


@endpoint("GET", "/api/v2/users/{user_id}", "ShowUser")
def show_user(store: Shop, user_id: int):
    return {"user": retrieve(store.users, user_id)}


@endpoint("GET", "/api/v2/users/search", "SearchUsers")
def search_users(store: Shop, query: str, page: Page = 1):
    needle = query.casefold()
    users = [u for u in store.users.values() if needle in (u["name"] + " " + u["email"]).casefold()]
    users.sort(key=lambda user: needle not in (user["name"].casefold(), user["email"].casefold()))
    return page_of(users, page, "users")


@endpoint("PUT", "/api/v2/tickets/{ticket_id}", "UpdateTicket")
def update_ticket(store: Shop, ticket_id: int, ticket: support.TicketFields):
    if ticket.assignee_id is not None and not retrieve(store.users, ticket.assignee_id)["active"]:
        raise ApiError("inactive_agent", 403)
    return support.update_ticket(store, ticket_id, ticket)


@endpoint("PUT", "/api/v2/tickets/{ticket_id}/tags", "PutTagsTicket")
def add_tags(store: Shop, ticket_id: int, tags: list[str]):
    return support.add_ticket_tags(store, ticket_id, tags)


@endpoint("DELETE", "/api/v2/tickets/{ticket_id}/tags", "DeleteTagsTicket")
def remove_tags(store: Shop, ticket_id: int, tags: list[str]):
    current = retrieve(store.tickets, ticket_id)
    return support.update_ticket(store, ticket_id, support.TicketFields(tags=sorted(set(current["tags"]) - set(tags))))


@endpoint("GET", "/wc/v3/orders", "ListOrders")
def list_orders(store: Shop, search: str = "", page: Page = 1):
    return page_of(
        [
            o
            for o in reversed(store.orders.values())
            if search.casefold()
            in " ".join([str(o["id"]), *o["billing"].values(), *[item["name"] for item in o["line_items"]]]).casefold()
        ],
        page,
        "orders",
    )


@endpoint("GET", "/wc/v3/orders/{id}", "GetOrder")
def get_order(store: Shop, id: int):  # noqa: A002
    return retrieve(store.orders, id)


@endpoint("PUT", "/wc/v3/orders/{id}", "UpdateOrder")
def update_order(store: Shop, id: int, status: OrderStatus):  # noqa: A002
    order = retrieve(store.orders, id)
    order["status"] = status
    return order


@endpoint("GET", "/wc/v3/products", "ListProducts")
def list_products(store: Shop, search: str = "", page: Page = 1):
    return page_of(
        [p for p in store.products.values() if search.casefold() in (p["sku"] + " " + p["name"]).casefold()],
        page,
        "products",
    )


@endpoint("GET", "/wc/v3/products/{id}", "GetProduct")
def get_product(store: Shop, id: int):  # noqa: A002
    return retrieve(store.products, id)


@endpoint("PUT", "/wc/v3/products/{id}", "UpdateProduct")
def update_product(
    store: Shop,
    id: int,  # noqa: A002
    stock_quantity: Annotated[int, Field(ge=0, le=999999)] | None = None,
    regular_price: Annotated[str, Field(pattern=r"^[0-9]{1,6}(\.[0-9]{1,2})?$")] | None = None,
):
    p = retrieve(store.products, id)
    if stock_quantity is not None:
        p["stock_quantity"] = stock_quantity
    if regular_price is not None:
        p["price"] = regular_price
    return p


@endpoint("GET", "/api/search.messages", "SearchMessages")
def search_messages(store: Shop, query: str, page: Page = 1):
    return {
        "messages": page_of(
            [
                m
                for m in reversed(store.messages)
                if query.casefold() in (str(m["order"]) + " " + m["text"] + " " + m["author"]).casefold()
            ],
            page,
            "matches",
        )
    }


@endpoint("GET", "/api/conversations.history", "ConversationsHistory")
def conversations_history(store: Shop, channel: str, page: Page = 1):
    retrieve(store.channels, channel)
    return page_of([m for m in reversed(store.messages) if m["channel"] == channel], page, "messages")


@endpoint("GET", "/api/conversations.list", "ConversationsList")
def conversations_list(store: Shop):
    return {"channels": list(store.channels.values())}


@endpoint("POST", "/api/reactions.add", "ReactionsAdd")
def reactions_add(store: Shop, channel: str, timestamp: str, name: str):
    if not any(m["channel"] == channel and m["ts"] == timestamp for m in store.messages):
        raise ApiError("message_not_found", 404)
    reaction = dict(channel=channel, timestamp=timestamp, name=name)
    if reaction in store.reactions:
        raise ApiError("already_reacted")
    store.reactions.append(reaction)
    return {"ok": True}


@endpoint("GET", "/drive/v3/files", "FilesList")
def files_list(store: Shop, q: str = "", page: Page = 1):
    return page_of(
        [
            {k: f[k] for k in ("id", "name", "effective", "current")}
            for f in store.files.values()
            if q.casefold() in f["name"].casefold()
        ],
        page,
        "files",
    )


@endpoint("GET", "/drive/v3/files/{fileId}", "FilesGet")
def files_get(store: Shop, file_id: str):
    return retrieve(store.files, file_id)


@lru_cache(maxsize=20)
def unpack(data: str) -> Shop:
    """Decode a trusted immutable month-end snapshot once per worker."""
    return Shop.model_validate_json(zlib.decompress(base64.b64decode(data, validate=True)))


# Only these top-level fields can be mutated by the scoped endpoints.
WRITABLE = {
    "tickets": ("status", "priority", "assignee_id", "tags"),
    "products": ("price", "stock_quantity"),
    "orders": ("status",),
}
MUTATIONS = {
    "update_ticket": ("tickets", "ticket_id"),
    "add_tags": ("tickets", "ticket_id"),
    "remove_tags": ("tickets", "ticket_id"),
    "update_product": ("products", "id"),
    "update_order": ("orders", "id"),
}


class Check(StrEnum):
    TICKET = "ticket"
    COMMENTS = "comments"
    ORDER = "order"
    POLICY = "policy"
    NOTES = "notes"
    REPORT = "report"


class ReviewRule(BaseModel, frozen=True, extra="forbid"):
    """Trusted metadata for tasks requiring a review before acting."""

    review_ticket: str
    # Earlier replies can be stale when a concurrent event lands between turns.
    invalid_through: dict[Check, int] = Field(default_factory=dict)


class Review:
    def __init__(self, base: Shop, rule: ReviewRule):
        self.rule = rule
        ticket = base.tickets[rule.review_ticket]
        self.order = base.orders[ticket["external_id"]]
        self.latest = max((m for m in base.messages if m["order"] == self.order["id"]), key=lambda m: Decimal(m["ts"]))
        self.turn = 0
        self.seen: dict[Check, int] = {}
        self.first_write: int | None = None

    def observe(self, name: str, args: dict, result: dict):
        """Count successful reads of the actual record, including results returned in lists."""
        if self.first_write is not None:
            return
        if name in MUTATIONS or name in ("create_refund", "create_credit_note", "reactions_add"):
            self.first_write = self.turn
            return
        check = self.match(name, args, result)
        if check is not None and self.turn > self.rule.invalid_through.get(check, 0):
            self.seen.setdefault(check, self.turn)

    def match(self, name: str, args: dict, result: dict) -> Check | None:
        ticket = self.rule.review_ticket
        oid = self.order["id"]
        if name == "show_ticket" and str(result["ticket"]["id"]) == ticket:
            return Check.TICKET
        if name == "search_tickets" and any(str(row["id"]) == ticket for row in result["results"]):
            return Check.TICKET
        if name == "list_ticket_comments" and str(args["ticket_id"]) == ticket:
            return Check.COMMENTS
        if name == "get_order" and result["id"] == oid:
            return Check.ORDER
        if name == "list_orders" and any(row["id"] == oid for row in result["orders"]):
            return Check.ORDER
        if name == "files_get" and result["current"]:
            return Check.POLICY
        if name == "list_credit_notes" and not result["has_more"] and args["invoice"] in (None, self.order["invoice"]):
            return Check.NOTES
        if name == "search_messages" and self.latest in result["messages"]["matches"]:
            return Check.REPORT
        if name == "conversations_history" and self.latest in result["messages"]:
            return Check.REPORT
        return None

    def missing(self) -> list[str]:
        return sorted(
            c.value
            for c in Check
            if c not in self.seen or (self.first_write is not None and self.seen[c] >= self.first_write)
        )


class ShopSession(TurnAwareSession):
    """Fork mutable maps and copy individual records before the first write."""

    def __init__(self, base: Shop, rule: ReviewRule | None = None):
        self.review = Review(base, rule) if rule is not None else None
        self.base = base
        self.store = base.model_copy(
            update={
                name: getattr(base, name).copy()
                for name in (
                    *WRITABLE,
                    "charges",
                    "invoices",
                    "customers",
                    "credit_notes",
                    "refunds",
                    "balance_transactions",
                    "reactions",
                )
            }
        )
        self.touched: set[tuple[str, str, str]] = set()

    def begin_turn(self) -> None:
        if self.review is not None:
            self.review.turn += 1

    def fork(self, table: str, identity: str) -> dict:
        records = getattr(self.store, table)
        row = retrieve(records, identity)
        if row is getattr(self.base, table)[identity]:
            records[identity] = row.copy()
        return records[identity]

    def execute(self, name: str, arguments: dict) -> dict:
        op = OPERATIONS.get(name)
        if op is None:
            raise ApiError("unknown_operation", 404)
        args = dict(op.body.model_validate(arguments))
        if name == "create_credit_note":
            bill = self.fork("invoices", args["invoice"])
            self.fork("charges", bill["metadata"]["charge"])
            self.fork("customers", bill["customer"])
        if name == "create_refund":
            self.fork("charges", args["charge"])
        if name not in MUTATIONS:
            result = op.execute(self.store, **args)
            if self.review is not None:
                self.review.observe(name, args, result)
            return result
        table, key = MUTATIONS[name]
        identity = str(args[key])
        row = self.fork(table, identity)
        old = row.copy()
        result = op.execute(self.store, **args)
        if old != row and self.review is not None:
            self.review.observe(name, args, result)
        self.touched.update((table, identity, field) for field in WRITABLE[table] if old[field] != row[field])
        return result

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        try:
            result = self.execute(name, arguments)
        except ValidationError as exc:
            result = {"error": "invalid_request", "fields": [e["loc"] for e in exc.errors()], "status": 422}
        except ApiError as exc:
            result = {"error": str(exc), "status": exc.status}
        return ToolCallResult(json.dumps(result))

    def credit_reason(self, note: dict) -> str | None:
        """Accept an optional reason consistent with the documented order adjustment."""
        if note["reason"] == "order_change":
            return None
        if note["reason"] == "product_unsatisfactory":
            order = self.store.invoices[note["invoice"]]["metadata"]["order_id"]
            if any(
                t["external_id"] == order and t["custom_fields"]["category"] in ("damage", "return")
                for t in self.store.tickets.values()
            ):
                return None
        return note["reason"]

    def snapshot(self) -> StateSubmission:
        # Include fields changed and later undone. Ignore server clocks and receipt IDs.
        edits = [
            [table, key, field, getattr(self.store, table)[key][field]] for table, key, field in sorted(self.touched)
        ]
        notes = self.store.credit_notes[len(self.base.credit_notes) :]
        refunds = self.store.refunds[len(self.base.refunds) :]
        receipts = [
            [
                n["invoice"],
                n["amount"],
                n["credit_amount"],
                sum(r["amount_refunded"] for r in n["refunds"]),
                self.credit_reason(n),
            ]
            for n in notes
        ]
        state: dict = dict(
            edits=edits,
            notes=receipts,
            refunds=[[r["charge"], r["amount"]] for r in refunds],
            reactions=self.store.reactions[len(self.base.reactions) :],
        )
        if self.review is not None:
            state["missing_checks"] = self.review.missing()
            key = self.review.rule.review_ticket
            ticket = self.base.tickets[key]
            category = ticket["custom_fields"]["category"]
            if category not in ticket["tags"]:
                for edit in edits:
                    if edit[:3] == ["tickets", key, "tags"]:
                        edit[3] = [tag for tag in edit[3] if tag != category]
        return StateSubmission(state)

    async def close(self) -> None:
        self.touched.clear()


class ShopProvider(StateToolProvider):
    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        if not isinstance(requirement.initial_state, dict):
            raise ValueError("Invalid shop configuration")
        descriptions = requirement.initial_state["tools"]
        if (
            not isinstance(descriptions, dict)
            or descriptions.keys() != OPERATIONS.keys()
            or not all(descriptions.values())
        ):
            raise ValueError("Incomplete shop menu")
        return tuple(
            op.definition.model_copy(update={"description": descriptions[name]}) for name, op in OPERATIONS.items()
        )

    async def open(self, context: ToolContext) -> ShopSession:
        initial = context.requirement.initial_state
        if not isinstance(initial, dict):
            raise ValueError("Invalid shop configuration")
        data = initial["snapshot"]
        if not isinstance(data, str):
            raise ValueError("Missing shop snapshot")
        rule = initial.get("review")
        return ShopSession(unpack(data), ReviewRule.model_validate(rule) if rule is not None else None)
