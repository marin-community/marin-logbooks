# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One graded OpenEnv episode driven by an OpenAI-compatible chat model.

Each environment adapter resets the environment, builds the first user prompt,
and knows how to interpret the environment's observation after a step. The
generic loop asks the model for tool calls (or a structured action for
single-action environments) and records every message, tool result, reward, and
timing detail in one JSON-serializable record.
"""

import asyncio
import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from openai import AsyncOpenAI
from openenv.core.env_server.mcp_types import CallToolAction

logger = logging.getLogger(__name__)

MAX_TOOL_RESULT_CHARS = 16_000
MAX_GENERATIONS = 40


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def _tool_result_text(result: Any) -> str:
    """Best-effort text of a tool result for the model's tool message."""

    observation = getattr(result, "observation", None)
    payload: Any = None
    if observation is not None:
        if getattr(observation, "error", None) is not None:
            payload = {"error": _jsonable(observation.error)}
        elif getattr(observation, "result", None) is not None:
            payload = observation.result
        else:
            payload = _jsonable(observation)
    else:
        payload = _jsonable(result)
    text = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    if len(text) > MAX_TOOL_RESULT_CHARS:
        text = text[:MAX_TOOL_RESULT_CHARS] + f"\n... [truncated {len(text) - MAX_TOOL_RESULT_CHARS} chars]"
    return text


def _tool_schemas(tools: list[Any]) -> list[dict[str, Any]]:
    schemas = []
    for tool in tools:
        function = {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.inputSchema if hasattr(tool, "inputSchema") else tool.input_schema,
        }
        schemas.append({"type": "function", "function": function})
    return schemas


@dataclass
class EpisodeOutcome:
    env: str
    episode: int
    task: dict[str, Any]
    record: dict[str, Any] = field(default_factory=dict)


def _edge_token(base_url: str) -> str | None:
    """Cloudflare Access user token for a Marin-hosted endpoint, if the host needs one."""

    if "iris.oa.dev" not in base_url:
        return None
    result = subprocess.run(
        ["cloudflared", "access", "token", "-app", "https://iris.oa.dev"],
        capture_output=True,
        text=True,
        check=True,
    )
    token = result.stdout.strip()
    if not token:
        raise RuntimeError("cloudflared returned an empty Cloudflare Access token")
    return token


class ChatModel:
    """Thin async wrapper over the served GLM endpoint."""

    def __init__(self, base_url: str, model: str, api_key: str = "unused", reasoning_effort: str = "low"):
        token = _edge_token(base_url)
        headers = {"cf-access-token": token} if token else None
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=14400.0, default_headers=headers)
        self.model = model
        self.reasoning_effort = reasoning_effort

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, max_tokens: int):
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.6,
            "extra_body": {"chat_template_kwargs": {"reasoning_effort": self.reasoning_effort}},
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        started = time.monotonic()
        response = await self.client.chat.completions.create(**kwargs)
        completion_s = time.monotonic() - started
        message = response.choices[0].message
        usage = response.usage
        details = getattr(usage, "completion_tokens_details", None)
        reasoning_tokens = getattr(details, "reasoning_tokens", None) if details is not None else None
        return {
            "role": "assistant",
            "content": message.content or "",
            "reasoning_content": getattr(message, "reasoning_content", None),
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments},
                }
                for call in (message.tool_calls or [])
            ],
            "usage": _jsonable(usage),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "reasoning_tokens": reasoning_tokens,
            "completion_s": completion_s,
            "reasoning_chars": len(getattr(message, "reasoning_content", None) or ""),
            "content_chars": len(message.content or ""),
            "finish_reason": response.choices[0].finish_reason,
        }


async def run_tool_episode(
    chat: ChatModel,
    env: Any,
    *,
    env_name: str,
    episode: int,
    task: dict[str, Any],
    prompt: str,
    system_prompt: str,
    extra_tools: list[dict[str, Any]] | None = None,
    tools: list[Any] | None = None,
    nudge: str | None = None,
    max_tokens: int = 8192,
    max_turns: int = 16,
    success_fn: Callable[[dict[str, Any]], float] | None = None,
) -> EpisodeOutcome:
    """Drive one MCP tool episode and return its trajectory."""

    started = time.monotonic()
    discovered = await env.list_tools() if tools is None else tools
    schemas = _tool_schemas(discovered) + list(extra_tools or [])
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    events: list[dict[str, Any]] = []
    total_reward = 0.0
    done = False
    rewards: list[float] = []
    verify_reward: float | None = None
    try:
        turns = max_turns + (1 if nudge else 0)
        for turn in range(turns):
            if turn >= MAX_GENERATIONS:
                break
            if nudge and turn == max_turns:
                messages.append({"role": "user", "content": nudge})
                events.append({"turn": turn, "nudge": nudge})
            assistant = await chat.complete(messages, schemas, max_tokens=max_tokens)
            messages.append(assistant)
            events.append({"turn": turn, "assistant": assistant})
            calls = assistant["tool_calls"]
            if not calls:
                events.append({"turn": turn, "note": "no tool call; ending episode"})
                break
            for call in calls:
                name = call["function"]["name"]
                try:
                    arguments = json.loads(call["function"]["arguments"] or "{}")
                except json.JSONDecodeError as exc:
                    messages.append(
                        {"role": "tool", "tool_call_id": call["id"], "content": f"invalid JSON arguments: {exc}"}
                    )
                    events.append({"turn": turn, "tool": name, "arguments_error": str(exc)})
                    continue
                step_started = time.monotonic()
                result = await env.step(CallToolAction(tool_name=name, arguments=arguments))
                step_s = time.monotonic() - step_started
                reward = result.reward
                if reward is not None:
                    rewards.append(float(reward))
                    total_reward += float(reward)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": _tool_result_text(result)})
                events.append(
                    {
                        "turn": turn,
                        "tool": name,
                        "arguments": arguments,
                        "reward": reward,
                        "done": result.done,
                        "env_step_s": step_s,
                        "observation": _jsonable(result.observation),
                        "metadata": _jsonable(result.metadata),
                    }
                )
                if result.done:
                    done = True
                    break
            if done:
                break
    finally:
        state = None
        try:
            state = _jsonable(await env.state())
        except Exception:
            logger.warning("could not read state", exc_info=True)
    elapsed = time.monotonic() - started
    # Environments that expose a verify tool score the episode there; a later
    # `done` action reports 0.0 and must not overwrite that outcome.
    final_reward = verify_reward if verify_reward is not None else (rewards[-1] if rewards else None)
    record = {
        "env": env_name,
        "episode": episode,
        "task": task,
        "messages": messages,
        "events": events,
        "state": state,
        "reward": final_reward,
        "verify_reward": verify_reward,
        "summed_step_reward": total_reward,
        "rewards": rewards,
        "done": done,
        "turns": len(events),
        "elapsed_s": elapsed,
    }
    if success_fn is not None:
        record["task_score"] = success_fn(record)
    return EpisodeOutcome(env=env_name, episode=episode, task=task, record=record)
