# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Session-local case search and linked application commands."""

import json
from functools import cache

from pydantic import JsonValue
from taskcompendium.models import FunctionDefinition, ProviderRequirement, StateSubmission

from rolloutengine.harness.shell import StateToolProvider, ToolCallResult, ToolContext

from .contracts import Add, Case, Increase, Input, Office, Record
from .registry import APPS, OPERATIONS, choices, lookup

INTERFACE = "office/v1"
READS = {"search_cases": "query", "open_case": "case_id", "read_record": "record_id"}


def definition(name: str, fields: tuple[str, ...]) -> FunctionDefinition:
    props: dict[str, JsonValue] = {k: {"type": "string"} for k in fields}
    return FunctionDefinition(
        name=name,
        parameters={
            "type": "object",
            "properties": props,
            "required": list[JsonValue](fields),
            "additionalProperties": False,
        },
    )


@cache
def operations(apps: tuple[str, ...]) -> dict[str, FunctionDefinition]:
    """Expose the same menu for all goals within a set of applications."""
    table = {name: definition(name, (field,)) for name, field in READS.items()}
    for app in apps:
        for op in APPS[app]:
            fields = (*op.requires, *(v.field for v in op.inputs.values()))
            if all("." not in f or f.startswith("team.") or f.partition(".")[0] in apps for f in fields):
                table[op.name] = definition(op.name, ("record_id", *op.inputs))
    return table


def applications(state: Office) -> tuple[str, ...]:
    return tuple(sorted(next(iter(state.cases.values())).links))


class Rejected(ValueError):
    pass


class OfficeSession:
    def __init__(self, state: Office):
        self.state = state
        self.tools = operations(applications(state))
        self.index = {rid: (case, app) for case in state.cases.values() for app, rid in case.links.items()}
        self.done: set[tuple[str, str]] = set()

    def search(self, query: str) -> dict:
        matches = {}
        for key, case in self.state.cases.items():
            summary = case.model_dump(include={"contact", "subject", "date"})
            if all(part in " ".join((key, *summary.values())).casefold() for part in query.casefold().split()):
                matches[key] = summary
        return matches

    def update(self, case: Case, record: Record, name: str, params: dict[str, str]) -> Record:
        _, op = OPERATIONS[name]
        for field, required in op.requires.items():
            target = (
                case.directory[required[5:]] if isinstance(required, str) and required.startswith("team.") else required
            )
            if lookup(field, self.state, case, record) != target:
                raise Rejected("prerequisite: " + field)
        for field, source in op.inputs.items():
            if params[field] not in choices(source, self.state, case, record):
                raise Rejected("invalid: " + field)
        changes: Record = {}
        for field, change in op.changes.items():
            if isinstance(change, Increase):
                current, amount = record[field], record[change.field]
                if not isinstance(current, int) or not isinstance(amount, int):
                    raise TypeError(field)
                changes[field] = current + change.sign * amount
            elif isinstance(change, Add):
                existing = record[field]
                if not isinstance(existing, list):
                    raise TypeError(field)
                item = params[field] if isinstance(change.value, Input) else change.value
                if item in existing:
                    raise Rejected("duplicate")
                changes[field] = [*existing, item]
            else:
                changes[field] = params[field] if isinstance(change, Input) else change
        record.update(changes)
        return record

    def transact(self, name: str, arguments: dict[str, JsonValue]) -> dict:
        if name not in self.tools:
            raise Rejected("unknown_tool")
        params = {k: v for k, v in arguments.items() if isinstance(v, str)}
        fields = (READS[name],) if name in READS else ("record_id", *OPERATIONS[name][1].inputs)
        if len(params) != len(arguments) or params.keys() != set(fields):
            raise Rejected("invalid_arguments")
        if name == "search_cases":
            return self.search(params["query"])
        if name == "open_case":
            case = self.state.cases.get(params["case_id"])
            if case is None:
                raise Rejected("unknown_case")
            return case.model_dump()
        rid = params.pop("record_id")
        if rid not in self.index:
            raise Rejected("unknown_record")
        case, app = self.index[rid]
        record = self.state.records[rid]
        if name == "read_record":
            return record
        if OPERATIONS[name][0] != app:
            raise Rejected("wrong_application")
        if (rid, name) in self.done:
            raise Rejected("duplicate")
        self.update(case, record, name, params)
        self.done.add((rid, name))
        return record

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        try:
            return ToolCallResult(json.dumps(self.transact(name, arguments)))
        except Rejected as exc:
            return ToolCallResult(json.dumps({"error": str(exc)}))

    def snapshot(self) -> StateSubmission:
        return StateSubmission(self.state.model_dump(mode="json"))

    async def close(self) -> None:
        self.index.clear()
        self.done.clear()
        self.state.records.clear()
        self.state.cases.clear()


class OfficeProvider(StateToolProvider):
    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        state = Office.model_validate(requirement.initial_state)
        return tuple(operations(applications(state)).values())

    async def open(self, context: ToolContext) -> OfficeSession:
        return OfficeSession(Office.model_validate(context.requirement.initial_state))
