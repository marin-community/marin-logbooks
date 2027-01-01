# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed local adapters for the public Stripe, Zendesk and Calendar API subsets."""

from collections.abc import Callable
from dataclasses import dataclass
from inspect import Parameter, signature
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, create_model
from taskcompendium.models import FunctionDefinition


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Store(Body):
    tickets: dict[str, dict]
    comments: dict[str, list[dict]]
    users: dict[str, dict]
    invoices: dict[str, dict]
    charges: dict[str, dict]
    customers: dict[str, dict]
    refunds: list[dict]
    credit_notes: list[dict]
    balance_transactions: list[dict]
    calendar_names: dict[str, str]
    calendars: dict[str, dict[str, dict]]

    def canonical(self) -> dict:
        """Compare business records, ignoring server clocks and unordered membership."""
        state = self.model_dump(mode="json")
        for ticket in state["tickets"].values():
            ticket.pop("updated_at")
            ticket["tags"].sort()
        # Line identity and the actual cents credited determine the financial effect.
        for note in state["credit_notes"]:
            # The same credited item may be submitted as several quantities.
            totals: dict[str, int] = {}
            for line in note["lines"]["data"]:
                key = line["invoice_line_item"]
                totals[key] = totals.get(key, 0) + line["amount"]
            note["lines"]["data"] = [
                {"invoice_line_item": key, "amount": amount} for key, amount in sorted(totals.items())
            ]
        for events in state["calendars"].values():
            for event in events.values():
                event["attendees"].sort(key=lambda x: x["email"])
        return state


class ApiError(ValueError):
    def __init__(self, reason: str, status: int = 400):
        super().__init__(reason)
        self.status = status


def retrieve[T](records: dict[str, T], identity: str | int) -> T:
    if str(identity) not in records:
        raise ApiError("resource_missing", 404)
    return records[str(identity)]


@dataclass(frozen=True)
class Endpoint:
    method: str
    path: str
    operation: str
    body: type[BaseModel]
    execute: Callable
    definition: FunctionDefinition


ROUTES: dict[str, Endpoint] = {}


def route(method: str, path: str, operation: str, *, table: dict[str, Endpoint] = ROUTES):
    """Build the model tool, validation and browser input contract from a single handler signature."""

    def decorate(function: Callable):
        fields: dict[str, Any] = {}
        for name, param in signature(function).parameters.items():
            if name == "store":
                continue
            default = ... if param.default == Parameter.empty else param.default
            fields[name] = (param.annotation, Field(default=default))
        body = create_model(function.__name__, __base__=Body, **fields)
        schema = body.model_json_schema()
        schema.pop("title")
        if function.__name__ in table:
            raise ValueError(function.__name__)
        definition = FunctionDefinition(name=function.__name__, parameters=schema)
        table[function.__name__] = Endpoint(method, path, operation, body, function, definition)
        return function

    return decorate
