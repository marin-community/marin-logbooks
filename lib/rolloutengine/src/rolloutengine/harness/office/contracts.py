# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Field updates, arguments and preconditions for the office applications."""

from dataclasses import dataclass, field
from random import Random

from pydantic import BaseModel, ConfigDict

type Value = str | int | list[str]
type Record = dict[str, Value]


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    contact: str
    subject: str
    date: str
    directory: dict[str, str]
    links: dict[str, str]


class Office(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    cases: dict[str, Case]
    records: dict[str, Record]

    def canonical(self) -> dict:
        """Preserve chronological histories and ignore insertion order in collections of options."""
        state = self.model_dump(mode="json")
        for record in state["records"].values():
            for name, value in record.items():
                if isinstance(value, list) and name != "history":
                    value.sort()
        return state


@dataclass(frozen=True)
class Input:
    """A public source field for the reference. The tool accepts other valid choices too."""

    field: str
    choices: tuple[str, ...] = ()


@dataclass(frozen=True)
class Add:
    value: str | Input


@dataclass(frozen=True)
class Increase:
    field: str
    sign: int = 1


@dataclass(frozen=True)
class Operation:
    name: str
    changes: dict[str, str | int | list[str] | Input | Add | Increase]
    requires: dict[str, str | int] = field(default_factory=dict)

    @property
    def inputs(self) -> dict[str, Input]:
        values = {k: v.value if isinstance(v, Add) else v for k, v in self.changes.items()}
        return {k: v for k, v in values.items() if isinstance(v, Input)}


def edit(name: str, requires: dict[str, str | int] | None = None, **changes) -> Operation:
    return Operation(name, changes, requires or {})


def assignee(role: str) -> Input:
    return Input("team." + role)


def serial(rng: Random, prefix: str) -> str:
    return f"{prefix}-{rng.randrange(10000,99999)}"
