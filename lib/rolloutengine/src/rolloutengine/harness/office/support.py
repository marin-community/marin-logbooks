# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Zendesk Ticketing subset with read-modify-write collisions and tag replacement."""

from datetime import datetime, timedelta
from typing import Literal

from .desk_api import ApiError, Body, Store, retrieve, route


class TicketFields(Body):
    status: Literal["open", "pending", "hold", "solved"] | None = None
    priority: Literal["low", "normal", "high", "urgent"] | None = None
    assignee_id: int | None = None
    tags: list[str] | None = None
    safe_update: bool | None = None
    updated_stamp: str | None = None


@route("GET", "/api/v2/tickets", "ListTickets")
def list_tickets(store: Store, external_id: str | None = None):
    return {"tickets": [t for t in store.tickets.values() if external_id is None or t["external_id"] == external_id]}


@route("GET", "/api/v2/tickets/{ticket_id}", "ShowTicket")
def show_ticket(store: Store, ticket_id: int):
    return {"ticket": retrieve(store.tickets, ticket_id)}


@route("GET", "/api/v2/tickets/{ticket_id}/comments", "ListTicketComments")
def list_ticket_comments(store: Store, ticket_id: int):
    return {"comments": retrieve(store.comments, ticket_id)}


@route("GET", "/api/v2/users", "ListUsers")
def list_users(store: Store):
    return {"users": list(store.users.values())}


def normalized(tags: list[str]) -> list[str]:
    if any(not t or any(c.isspace() for c in t) for t in tags):
        raise ApiError("invalid_tag", 422)
    return sorted(set(tags))


@route("PUT", "/api/v2/tickets/{ticket_id}", "UpdateTicket")
def update_ticket(store: Store, ticket_id: int, ticket: TicketFields):
    current = retrieve(store.tickets, ticket_id)
    if current["status"] == "closed":
        raise ApiError("ticket_closed", 422)
    if ticket.safe_update is not None and ticket.updated_stamp != current["updated_at"]:
        raise ApiError("update_conflict", 409)
    changes = ticket.model_dump(exclude_none=True, exclude={"safe_update", "updated_stamp"})
    if not changes:
        raise ApiError("empty_update", 422)
    if ticket.assignee_id is not None and retrieve(store.users, ticket.assignee_id)["role"] != "agent":
        raise ApiError("assignee_must_be_agent", 422)
    if ticket.tags is not None:
        changes["tags"] = normalized(ticket.tags)
    changes["updated_at"] = (datetime.fromisoformat(current["updated_at"]) + timedelta(seconds=1)).isoformat()
    current.update(changes)
    return {"ticket": current}


@route("PUT", "/api/v2/tickets/{ticket_id}/tags", "PutTagsTicket")
def add_ticket_tags(store: Store, ticket_id: int, tags: list[str]):
    current = retrieve(store.tickets, ticket_id)
    update_ticket(store, ticket_id, TicketFields(tags=current["tags"] + tags))
    return {"tags": current["tags"]}
