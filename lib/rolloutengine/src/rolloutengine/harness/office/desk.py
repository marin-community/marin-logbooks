# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One isolated local service desk per attempt. No outbound HTTP, credentials or shell."""

import json

from pydantic import JsonValue, ValidationError
from taskcompendium.models import FunctionDefinition, ProviderRequirement, StateSubmission

from rolloutengine.harness.shell import StateToolProvider, ToolCallResult, ToolContext

from . import calendar_api, payments, support
from .desk_api import ROUTES, ApiError, Body, Store

INTERFACE = "desk/v2"
SERVICES = {payments.__name__: "Stripe", support.__name__: "Zendesk", calendar_api.__name__: "Google Calendar"}


class CreditContext(Body):
    """Optional details that correctly describe a particular invoice credit."""

    invoice: str
    reason: payments.CreditReason
    line: str | None = None


class DeskSetup(Body):
    records: Store
    credit_context: CreditContext | None = None
    optional_refund_reason: payments.RefundReason | None = None
    descriptions: dict[str, str] | None = None
    aggregate_refunds_for: str | None = None
    flexible_separator_event: str | None = None


class DeskSession:
    def __init__(self, setup: DeskSetup):
        self.state = setup.records
        self.credit_context = setup.credit_context
        self.previous_notes = len(self.state.credit_notes)
        self.optional_refund_reason = setup.optional_refund_reason
        self.previous_refunds = len(self.state.refunds)
        self.aggregate_refunds_for = setup.aggregate_refunds_for
        self.flexible_separator_event = setup.flexible_separator_event
        if self.flexible_separator_event:
            self.initial_summary = self.state.calendars["primary"][self.flexible_separator_event]["summary"]

    def transact(self, name: str, arguments: dict[str, JsonValue]) -> dict:
        endpoint = ROUTES.get(name)
        if endpoint is None:
            raise ApiError("unknown_operation", 404)
        body = endpoint.body.model_validate(arguments)
        return endpoint.execute(self.state, **dict(body))

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        try:
            result = self.transact(name, arguments)
        except ValidationError as error:
            result = {"status": 422, "error": "invalid_request", "fields": [e["loc"] for e in error.errors()]}
        except ApiError as error:
            result = {"status": error.status, "error": str(error)}
        return ToolCallResult(json.dumps(result))

    def snapshot(self) -> StateSubmission:
        # Compare only the permitted equivalents on a copy. Keep all original receipts.
        state = self.state.canonical()
        if event_id := self.flexible_separator_event:
            event = state["calendars"]["primary"][event_id]
            if event["summary"].replace(" • ", " · ") == self.initial_summary.replace(" • ", " · "):
                event["summary"] = self.initial_summary
        if charge := self.aggregate_refunds_for:
            receipts = state["refunds"][self.previous_refunds :]
            if len(receipts) > 1 and len(state["credit_notes"]) == self.previous_notes:
                first = receipts[0]
                if first["charge"] == charge and all(
                    row == dict(first, id=row["id"], amount=row["amount"]) for row in receipts
                ):
                    first["amount"] = sum(row["amount"] for row in receipts)
                    del state["refunds"][self.previous_refunds + 1 :]
        if self.optional_refund_reason is not None:
            for refund in state["refunds"][self.previous_refunds :]:
                if refund["reason"] == self.optional_refund_reason:
                    refund["reason"] = None
        context = self.credit_context
        if context is not None:
            for note in state["credit_notes"][self.previous_notes :]:
                if note["invoice"] != context.invoice:
                    continue
                if note["reason"] == context.reason:
                    note["reason"] = None
                lines = note["lines"]["data"]
                if context.line and lines == [{"invoice_line_item": context.line, "amount": note["amount"]}]:
                    lines.clear()
        return StateSubmission(state)

    async def close(self) -> None:
        for name in Store.model_fields:
            getattr(self.state, name).clear()


class DeskProvider(StateToolProvider):
    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        descriptions = DeskSetup.model_validate(requirement.initial_state).descriptions
        if descriptions is None:
            return tuple(endpoint.definition for endpoint in ROUTES.values())
        if descriptions.keys() != ROUTES.keys() or any(not text.strip() for text in descriptions.values()):
            raise ValueError("Expected one nonempty description per desk operation")
        return tuple(
            endpoint.definition.model_copy(update={"description": descriptions[name]})
            for name, endpoint in ROUTES.items()
        )

    async def open(self, context: ToolContext) -> DeskSession:
        return DeskSession(DeskSetup.model_validate(context.requirement.initial_state).model_copy(deep=True))
