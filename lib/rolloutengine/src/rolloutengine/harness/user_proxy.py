# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve the ``user-proxy-v1`` ``ask_user`` tool via a pluggable open-weights user model."""

import asyncio
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Protocol

from openai import AsyncOpenAI
from pydantic import JsonValue
from taskcompendium.models import FunctionDefinition, ProviderRequirement
from taskcompendium.user_proxy import ASK_USER_TOOL, UserPersona, UserProxyState

from rolloutengine.harness.shell import ToolCallResult, ToolContext

END_CONVERSATION_TOKEN = "<|endconversation|>"
BUDGET_EXHAUSTED_REPLY = "I don't have time for more questions. Please go ahead and finish with what we discussed."
CONVERSATION_ENDED_REPLY = "That covers everything I have to add. Please go ahead and give your final response."
EMPTY_REPLY_FALLBACK = "Up to you—use standard conventions."

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", re.DOTALL)

_PERSONA_INSTRUCTIONS: Mapping[UserPersona, str] = MappingProxyType(
    {
        UserPersona.COOPERATIVE: (
            "Respond naturally and concisely (1-2 sentences) as a regular user answering the assistant's question."
        ),
        UserPersona.TERSE: "Respond in as few words as possible (one short phrase or sentence), casually and tersely.",
        UserPersona.IMPATIENT: (
            "Sound slightly rushed and blunt. Give minimal direct answers without pleasantries or extra explanation."
        ),
        UserPersona.DETAILED: (
            "Give clear, direct answers to the specific point asked, but still never volunteer unasked requirements."
        ),
        UserPersona.ADVERSARIAL: (
            "Be guarded and skeptical of vague questions. Only reveal a requirement when the assistant asks "
            "specifically about that aspect; push back briefly if the question is overly broad."
        ),
    }
)


class UserModelFormat(StrEnum):
    """Prompting protocol expected by the user-model serving endpoint."""

    ROLEPLAY_CHAT = "roleplay_chat"
    FLIPPED_USERLM = "flipped_userlm"


@dataclass(frozen=True)
class UserModelRequest:
    """One chat-completion request to a user-model backend."""

    messages: tuple[dict[str, str], ...]
    max_tokens: int
    temperature: float
    top_p: float
    stop: tuple[str, ...] = ()


@dataclass(frozen=True)
class UserModelResponse:
    """One cleaned reply from a user-model backend."""

    text: str
    ended_conversation: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0


class UserModelBackend(Protocol):
    """Async text-generation interface backing ``UserProxyProvider``."""

    async def generate(self, request: UserModelRequest) -> UserModelResponse: ...

    async def close(self) -> None: ...


@dataclass(frozen=True)
class OpenAIUserModelConfig:
    """Connection and decoding settings for an OpenAI-compatible vLLM user-model endpoint."""

    base_url: str
    model: str
    api_key: str = "unused"
    format: UserModelFormat = UserModelFormat.ROLEPLAY_CHAT
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 256
    timeout: float = 60.0
    max_concurrency: int = 128
    extra_body: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ValueError("base_url must be nonempty")
        if not self.model.strip():
            raise ValueError("model must be nonempty")
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive: {self.max_tokens!r}")
        if self.timeout <= 0:
            raise ValueError(f"timeout must be positive: {self.timeout!r}")
        if self.max_concurrency <= 0:
            raise ValueError(f"max_concurrency must be positive: {self.max_concurrency!r}")


def strip_reasoning_and_control_tokens(raw_text: str) -> tuple[str, bool]:
    """Remove private reasoning tags and detect UserLM's ``<|endconversation|>`` stop token."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    ended = END_CONVERSATION_TOKEN in cleaned
    cleaned = cleaned.replace(END_CONVERSATION_TOKEN, "").strip()
    return cleaned, ended


def render_roleplay_system_prompt(state: UserProxyState) -> str:
    """Render a disclosure-disciplined system prompt for a role-playing chat model."""
    brief = state.brief
    persona_line = state.persona_note or _PERSONA_INSTRUCTIONS[state.persona]
    lines = [
        "You are simulating the human user in a conversation with an AI assistant.",
        "You already sent this opening request to the assistant:",
        f'"""\n{brief.opening_prompt}\n"""',
        "",
        f"Your underlying goal: {brief.task_intent}",
    ]
    if brief.hidden_facts:
        lines.append("")
        lines.append("Your private requirements (do NOT dump these unprompted):")
        for index, fact in enumerate(brief.hidden_facts, start=1):
            lines.append(f"{index}. [{fact.category}] {fact.statement}")
    lines.extend(
        [
            "",
            "Strict disclosure rules:",
            "- Answer ONLY what the assistant specifically asks about.",
            "- NEVER volunteer hidden requirements that the assistant did not ask about.",
            "- NEVER contradict any requirement listed above.",
            f"- {brief.unconstrained_policy}",
            "- NEVER solve the task, write code for the assistant, or reveal expected answers.",
            f"- Style: {persona_line}",
            "- Reply directly as the user in plain text without meta-commentary or speaker labels.",
        ]
    )
    return "\n".join(lines)


def render_flipped_userlm_intent(state: UserProxyState) -> str:
    """Render the task intent in the system message format expected by flipped-dialogue UserLMs."""
    brief = state.brief
    lines = [
        f"You are a user with the following goal: {brief.task_intent}",
    ]
    if brief.hidden_facts:
        lines.append(
            "Specific requirements you have in mind (share a requirement only when the assistant asks about it):"
        )
        for fact in brief.hidden_facts:
            lines.append(f"- ({fact.category}) {fact.statement}")
    lines.append(brief.unconstrained_policy)
    if state.persona_note:
        lines.append(f"Communication style: {state.persona_note}")
    elif state.persona != UserPersona.COOPERATIVE:
        lines.append(f"Communication style: {_PERSONA_INSTRUCTIONS[state.persona]}")
    return "\n".join(lines)


def build_user_model_messages(
    state: UserProxyState,
    history: tuple[tuple[str, str], ...],
    question: str,
    model_format: UserModelFormat,
) -> tuple[dict[str, str], ...]:
    """Construct chat messages for either a role-play chat model or a flipped-dialogue UserLM."""
    if model_format == UserModelFormat.FLIPPED_USERLM:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": render_flipped_userlm_intent(state)},
            {"role": "user", "content": state.brief.opening_prompt},
        ]
        for prev_question, prev_reply in history:
            messages.append({"role": "assistant", "content": prev_question})
            messages.append({"role": "user", "content": prev_reply})
        messages.append({"role": "assistant", "content": question})
        return tuple(messages)

    messages = [{"role": "system", "content": render_roleplay_system_prompt(state)}]
    for prev_question, prev_reply in history:
        messages.append({"role": "user", "content": prev_question})
        messages.append({"role": "assistant", "content": prev_reply})
    messages.append({"role": "user", "content": question})
    return tuple(messages)


class OpenAIUserModelBackend:
    """Async OpenAI-compatible client for serving a user simulator on vLLM."""

    def __init__(self, config: OpenAIUserModelConfig):
        self.config = config
        self._client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=config.timeout,
        )
        self._semaphore = asyncio.Semaphore(config.max_concurrency)

    async def generate(self, request: UserModelRequest) -> UserModelResponse:
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": list(request.messages),
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
        }
        if request.stop:
            kwargs["stop"] = list(request.stop)
        if self.config.extra_body:
            kwargs["extra_body"] = dict(self.config.extra_body)
        async with self._semaphore:
            completion = await self._client.chat.completions.create(**kwargs)
        raw_content = completion.choices[0].message.content or ""
        cleaned, ended = strip_reasoning_and_control_tokens(raw_content)
        usage = completion.usage
        return UserModelResponse(
            text=cleaned,
            ended_conversation=ended,
            prompt_tokens=usage.prompt_tokens if usage is not None else 0,
            completion_tokens=usage.completion_tokens if usage is not None else 0,
        )

    async def close(self) -> None:
        await self._client.close()


@dataclass
class UserProxySession:
    """Per-episode state enforcing question budget and tracking user-simulator dialogue history."""

    state: UserProxyState
    backend: UserModelBackend
    model_format: UserModelFormat
    temperature: float
    top_p: float
    max_tokens: int
    questions_asked: int = 0
    conversation_ended: bool = False
    history: list[tuple[str, str]] = field(default_factory=list)

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        question = arguments.get("question")
        if name != ASK_USER_TOOL.name or set(arguments) != {"question"} or not isinstance(question, str):
            return ToolCallResult(json.dumps({"error": f"{ASK_USER_TOOL.name} requires one string question"}))
        cleaned_question = question.strip()
        if not cleaned_question:
            return ToolCallResult(json.dumps({"error": f"{ASK_USER_TOOL.name} requires a nonempty question"}))
        if self.questions_asked >= self.state.max_questions:
            return ToolCallResult(
                json.dumps(
                    {
                        "reply": BUDGET_EXHAUSTED_REPLY,
                        "remaining_questions": 0,
                        "budget_exhausted": True,
                    }
                )
            )
        if self.conversation_ended:
            return ToolCallResult(
                json.dumps(
                    {
                        "reply": CONVERSATION_ENDED_REPLY,
                        "remaining_questions": 0,
                        "conversation_ended": True,
                    }
                )
            )
        messages = build_user_model_messages(
            self.state,
            tuple(self.history),
            cleaned_question,
            self.model_format,
        )
        request = UserModelRequest(
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        response = await self.backend.generate(request)
        reply = response.text or (CONVERSATION_ENDED_REPLY if response.ended_conversation else EMPTY_REPLY_FALLBACK)
        self.questions_asked += 1
        if response.ended_conversation:
            self.conversation_ended = True
        self.history.append((cleaned_question, reply))
        remaining = 0 if self.conversation_ended else max(0, self.state.max_questions - self.questions_asked)
        return ToolCallResult(
            json.dumps(
                {
                    "reply": reply,
                    "remaining_questions": remaining,
                    "conversation_ended": self.conversation_ended,
                }
            )
        )

    async def close(self) -> None:
        pass


class UserProxyProvider:
    """Serve ``ask_user`` for ``user-proxy-v1`` requirements via a configured user-model backend."""

    def __init__(
        self,
        backend: UserModelBackend,
        *,
        model_format: UserModelFormat = UserModelFormat.ROLEPLAY_CHAT,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 256,
    ):
        self.backend = backend
        self.model_format = model_format
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

    @classmethod
    def from_openai_config(cls, config: OpenAIUserModelConfig) -> "UserProxyProvider":
        return cls(
            OpenAIUserModelBackend(config),
            model_format=config.format,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
        )

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return (ASK_USER_TOOL,)

    async def open(self, context: ToolContext) -> UserProxySession:
        state = UserProxyState.model_validate(context.requirement.initial_state)
        return UserProxySession(
            state=state,
            backend=self.backend,
            model_format=self.model_format,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
        )

    async def close(self) -> None:
        await self.backend.close()
