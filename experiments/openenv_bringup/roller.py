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

import httpx
from openai import APIConnectionError, AsyncOpenAI
from openenv.core.env_server.mcp_types import CallToolAction

from experiments.openenv_bringup.inkling_tool_parser import parse_turn

logger = logging.getLogger(__name__)

MAX_TOOL_RESULT_CHARS = 16_000
MAX_GENERATIONS = 40
HEALTH_PROBE_TIMEOUT_S = 8.0
WEDGE_PROBE_INTERVAL_S = 90.0
WEDGE_PROBE_FAILURES = 2
MAX_ENDPOINT_ATTEMPTS = 3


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


def _headers_for(base_url: str) -> dict[str, str] | None:
    token = _edge_token(base_url)
    return {"cf-access-token": token} if token else None


async def _first_answering_url(base_urls: list[str]) -> str | None:
    """First endpoint in ``base_urls`` that answers ``/v1/models`` promptly.

    A replica that restarted keeps no promise about its old port, and a wedged
    replica keeps the port open while never answering. Probing distinguishes the
    two from a rollout worker that would otherwise retry a dead port forever.
    """

    async with httpx.AsyncClient(timeout=HEALTH_PROBE_TIMEOUT_S) as client:
        for base_url in base_urls:
            try:
                response = await client.get(f"{base_url.rstrip('/')}/models")
            except httpx.HTTPError:
                continue
            if response.status_code == 200:
                return base_url
    return None


class ChatModel:
    """Thin async wrapper over a per-replica endpoint with failover.

    Rollout workers are pinned to one replica endpoint so each replica keeps a
    bounded client count, but a replica restart re-allocates its service port.
    On connection failure the worker re-probes the full endpoint list and moves
    to the first replica that answers instead of retrying a dead address.

    A wedged replica is worse than a dead one: the port stays open and the
    request never returns, and a turn can legitimately run for half an hour, so
    a read timeout cannot tell the two apart. While a completion is in flight
    the endpoint is polled every ``WEDGE_PROBE_INTERVAL_S``; two consecutive
    failed probes cancel the request and retry it on another replica.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "unused",
        reasoning_effort: str = "low",
        fallback_base_urls: list[str] | None = None,
        tool_mode: str = "server",
    ):
        if tool_mode not in ("server", "client"):
            raise ValueError(f"unknown tool_mode {tool_mode!r}")
        self.tool_mode = tool_mode
        self.base_url = base_url.rstrip("/")
        self.fallback_base_urls = [url.rstrip("/") for url in (fallback_base_urls or []) if url]
        self.api_key = api_key
        self.client = self._make_client(self.base_url, api_key)
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.failovers = 0

    def _make_client(self, base_url: str, api_key: str) -> AsyncOpenAI:
        return AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=14400.0, default_headers=_headers_for(base_url))

    async def _failover(self) -> bool:
        candidates = [url for url in self.fallback_base_urls if url != self.base_url]
        replacement = await _first_answering_url(candidates)
        if replacement is None:
            return False
        logger.warning("endpoint %s stopped answering; moving to %s", self.base_url, replacement)
        self.base_url = replacement
        self.client = self._make_client(replacement, self.api_key)
        self.failovers += 1
        return True

    async def _endpoint_answers(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=HEALTH_PROBE_TIMEOUT_S) as client:
                response = await client.get(f"{self.base_url}/models")
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    async def _watch(self, request: asyncio.Task) -> None:
        streak = 0
        while not request.done():
            await asyncio.sleep(WEDGE_PROBE_INTERVAL_S)
            if request.done():
                return
            if await self._endpoint_answers():
                streak = 0
                continue
            streak += 1
            if streak >= WEDGE_PROBE_FAILURES:
                logger.warning("endpoint %s is wedged; abandoning the request", self.base_url)
                request.cancel()
                return

    async def _complete_with_watch(self, kwargs: dict[str, Any]):
        """One completion, retried on another replica if this one wedges or dies."""

        last_error: Exception | None = None
        for _ in range(MAX_ENDPOINT_ATTEMPTS):
            request = asyncio.create_task(self.client.chat.completions.create(**kwargs))
            watcher = asyncio.create_task(self._watch(request))
            try:
                return await request
            except asyncio.CancelledError:
                last_error = RuntimeError(f"replica {self.base_url} wedged mid-request")
            except APIConnectionError as error:
                last_error = error
            finally:
                watcher.cancel()
            if not await self._failover():
                break
        if last_error is not None:
            raise last_error
        raise RuntimeError("no replica answered")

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
        response = await self._complete_with_watch(kwargs)
        completion_s = time.monotonic() - started
        message = response.choices[0].message
        usage = response.usage
        details = getattr(usage, "completion_tokens_details", None)
        reasoning_tokens = getattr(details, "reasoning_tokens", None) if details is not None else None
        if self.tool_mode == "client":
            turn = parse_turn(message.content or "")
            return {
                "role": "assistant",
                "content": turn.content,
                "reasoning_content": turn.reasoning_content,
                "tool_calls": turn.tool_calls,
                "malformed_tool_call": turn.malformed,
                "usage": _jsonable(usage),
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "reasoning_tokens": reasoning_tokens,
                "completion_s": completion_s,
                "reasoning_chars": len(turn.reasoning_content or ""),
                "content_chars": len(turn.content),
                "finish_reason": response.choices[0].finish_reason,
            }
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
