# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Registry of office applications and their commands. No goals or grading data."""

from . import clients, commerce, people, purchasing, travel
from .contracts import Case, Input, Office, Record, Value

SUITES = {
    "travel": travel,
    "orders": commerce,
    "clients": clients,
    "onboarding": people,
    "procurement": purchasing,
}
APPS = {name: actions for module in SUITES.values() for name, actions in module.APPS.items()}
OPERATIONS = {op.name: (app, op) for app, actions in APPS.items() for op in actions}
if len(OPERATIONS) != sum(len(actions) for actions in APPS.values()):
    raise ValueError("Application tools need unique names")


def lookup(source: str, state: Office, case: Case, record: Record) -> Value:
    owner, sep, key = source.partition(".")
    if not sep:
        return record[source]
    if owner == "team":
        return case.directory[key]
    return state.records[case.links[owner]][key]


def choices(source: Input, state: Office, case: Case, record: Record) -> list[Value]:
    if source.field.startswith("team."):
        return list(case.directory.values())
    return [lookup(field, state, case, record) for field in source.choices or (source.field,)]
