# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One isolated local service desk per attempt. No outbound HTTP, credentials or shell."""

import json

from pydantic import JsonValue, ValidationError
from taskcompendium.models import FunctionDefinition, ProviderRequirement, StateSubmission

from rolloutengine.harness.shell import StateToolProvider, ToolCallResult, ToolContext

from . import calendar_api, payments, support
from .desk_api import ROUTES, ApiError, Store

INTERFACE = "desk/v1"
SERVICES = {payments.__name__: "Stripe", support.__name__: "Zendesk", calendar_api.__name__: "Google Calendar"}


class DeskSession:
    def __init__(self, state: Store):
        self.state = state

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
        return StateSubmission(self.state.canonical())

    async def close(self) -> None:
        for name in Store.model_fields:
            getattr(self.state, name).clear()


class DeskProvider(StateToolProvider):
    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return tuple(endpoint.definition for endpoint in ROUTES.values())

    async def open(self, context: ToolContext) -> DeskSession:
        return DeskSession(Store.model_validate(context.requirement.initial_state).model_copy(deep=True))
