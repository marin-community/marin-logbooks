# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``user-proxy-v1`` tool-provider contract: an ``ask_user`` tool backed by a grounded user brief.

A task declares its hidden behavioral brief in ``ProviderRequirement.initial_state`` using
``UserProxyState``. Hidden briefs contain behavioral, formatting, and edge-case constraints
withheld from Turn 1, never implementation code or expected answers. The runtime supplies the
user-model backend, enforces the per-episode question budget, and returns each reply as a JSON
tool observation.
"""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from taskcompendium.models import FunctionDefinition, ProviderRequirement

USER_PROXY_ACTION_INTERFACE = "user-proxy-v1"
ASK_USER_TOOL = FunctionDefinition(
    name="ask_user",
    description=(
        "Ask the user a focused clarifying question when requirements, edge cases, or the expected "
        "delivery format are underspecified. Do not call this when the prompt already gives all "
        "details needed to complete the task."
    ),
    parameters={
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "A concise clarifying question for the user.",
            }
        },
        "required": ["question"],
        "additionalProperties": False,
    },
)

DEFAULT_UNCONSTRAINED_POLICY = (
    "If the assistant asks about something not specified in your requirements, say it is up to them "
    "or to use standard conventions."
)
DEFAULT_MAX_QUESTIONS = 5


class UserPersona(StrEnum):
    """Communication style for the simulated user."""

    COOPERATIVE = "cooperative"
    TERSE = "terse"
    IMPATIENT = "impatient"
    DETAILED = "detailed"
    ADVERSARIAL = "adversarial"


class HiddenFact(BaseModel):
    """One grounded behavioral or packaging constraint withheld from Turn 1."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(min_length=1)
    category: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    disclosure_topics: tuple[str, ...] = ()


class UserBrief(BaseModel):
    """Task-grounded brief seen only by the user simulator, never by the policy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_intent: str = Field(min_length=1)
    opening_prompt: str = Field(min_length=1)
    hidden_facts: tuple[HiddenFact, ...] = ()
    unconstrained_policy: str = Field(default=DEFAULT_UNCONSTRAINED_POLICY, min_length=1)


class UserProxyState(BaseModel):
    """Per-task state serialized in ``ProviderRequirement.initial_state`` for ``user-proxy-v1``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    brief: UserBrief
    persona: UserPersona = UserPersona.COOPERATIVE
    max_questions: int = Field(default=DEFAULT_MAX_QUESTIONS, ge=1, le=20)
    persona_note: str | None = Field(default=None, min_length=1)


def user_proxy_requirement(state: UserProxyState) -> ProviderRequirement:
    """A ``user-proxy-v1`` requirement carrying ``state``."""
    return ProviderRequirement(
        action_interface=USER_PROXY_ACTION_INTERFACE,
        initial_state=state.model_dump(mode="json"),
    )
