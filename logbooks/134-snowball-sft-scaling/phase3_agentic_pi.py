# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Phase 3 Pi agent harness with no compaction, stdin instructions, and v4 sticky finish notices.

Matches the aai-open@31f8d847 Arm F + response-budget protocol on top of Marin's
``rolloutengine.agents.pi`` and ``ModelRelay``:
- Pi runs with ``compaction.enabled = false`` at 131,072 context and 16,384 max tokens/turn.
- Task instructions are delivered via stdin (``< instruction.md``) rather than argv so
  agent ``pkill -f`` commands cannot kill the Pi process itself (aai-open #219).
- Before every turn, the relay counts exact prompt tokens via vLLM ``/tokenize`` and tracks
  cumulative generated tokens. Whichever budget approaches first (near-window context or
  cumulative response budget) appends the verbatim aai-open v4 sticky finish notice
  (``FINISH_WARN`` / ``FINISH_FINAL``), clamps the penultimate turn to preserve a final
  turn, and stops cleanly with a synthetic ``stop`` turn when exhausted so the verifier
  grades the workspace as it stands.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import shlex
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from rolloutengine.agents.environment import MachineEnvironment
from rolloutengine.agents.model_relay import ModelRelay, PromptTokenizer, serve_model_relay
from rolloutengine.agents.pi.agent import (
    AGENT_LOGS_DIR,
    AUTHENTICATION_FAILURE_MARKER,
    CONNECTION_FAILURE_MARKER,
    CONTEXT_LENGTH_FAILURE_MARKER,
    ENDPOINT_ENV_FILENAME,
    HTTP_IDLE_TIMEOUT_MS,
    OUTPUT_FILENAME,
    PROVIDER,
    PROVIDER_CONFIG_RELATIVE_PATH,
    REGISTER_SETTINGS_SCRIPT,
    SETTINGS_CONFIG_RELATIVE_PATH,
    VALIDATE_OUTPUT_SCRIPT,
    AgentKilledBySignalError,
    ContextLengthExceededError,
    ModelAuthenticationError,
    NonZeroAgentExitCodeError,
    PiAgent,
    PiHarness,
    PiOptions,
    mcp_servers,
    task_instruction,
)
from rolloutengine.harness.core import HarnessContext
from rolloutengine.harness.external import AgentCompletion, AgentHarness, LengthStopPolicy, ReplyMatch
from rolloutengine.models import ModelTurn, Prompt, TokenUsage

logger = logging.getLogger(__name__)

# Verbatim aai-open@31f8d847 tb_agents/pi_context_limit.py notices and markers.
NOTICE_SEP = "\n\n"
CAP_MARK = "[harbor-gen context cap reached; episode ended by the generation harness]"
RESPONSE_CAP_MARK = "[harbor-gen response cap reached; episode ended by the generation harness]"
FINISH_WARN = (
    "[Harness notice] About {remaining:,} tokens of context remain in this session. When they run out, "
    "the session ends and your work is graded as it stands. Start wrapping up: finish your current line "
    "of reasoning and deliver your final answer or deliverables in the form and location the task asks "
    "for."
)
FINISH_FINAL = (
    "[Harness notice] The context is almost full: this is your final turn (about {budget:,} tokens). "
    "Deliver your final answer or deliverables now, in the form and location the task asks for."
)
RESPONSE_WARN = (
    "[Harness notice] About {remaining:,} tokens of response budget remain in this session. When they run out, "
    "the session ends and your work is graded as it stands. Start wrapping up: finish your current line "
    "of reasoning and deliver your final answer or deliverables in the form and location the task asks "
    "for."
)
RESPONSE_FINAL = (
    "[Harness notice] The response budget is almost full: this is your final turn (about {budget:,} tokens). "
    "Deliver your final answer or deliverables now, in the form and location the task asks for."
)

INSTRUCTION_FILENAME = "instruction.md"
MIN_GENERATION_HEADROOM = 128


@dataclass(frozen=True)
class FinishNoticePolicy:
    """Near-window and cumulative response-budget finish notice thresholds."""

    context_window: int = 131_072
    max_output_tokens: int = 16_384
    context_warn_remaining: int = 24_000
    context_reserve: int = 17_000
    response_warn_tokens: int | None = None
    response_allowance_tokens: int | None = None
    response_final_reserve: int = 4_000

    @property
    def response_total_budget(self) -> int | None:
        if self.response_warn_tokens is None or self.response_allowance_tokens is None:
            return None
        return self.response_warn_tokens + self.response_allowance_tokens


def _content_base_hash(content: Any) -> str:
    if isinstance(content, str):
        raw = content
    else:
        raw = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _append_notice(message: dict[str, Any], notice: str) -> dict[str, Any]:
    updated = copy.deepcopy(message)
    content = updated.get("content")
    if isinstance(content, str):
        updated["content"] = f"{content}{NOTICE_SEP}{notice}" if content else notice
    elif isinstance(content, list):
        updated["content"] = [*content, {"type": "text", "text": notice}]
    elif content is None:
        updated["content"] = notice
    return updated


def _tokenization_payload(prompt: Prompt, model: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": list(prompt.messages),
        "add_generation_prompt": True,
    }
    extra = prompt.options.get("extra_body")
    if isinstance(extra, dict):
        for key in ("chat_template", "chat_template_kwargs", "documents", "mm_processor_kwargs"):
            if key in extra:
                payload[key] = extra[key]
    if "tools" in prompt.options:
        payload["tools"] = prompt.options["tools"]
    return payload


@dataclass
class StickyFinishBudget:
    """Apply aai-open v4 sticky finish notices and budget clamping across one episode."""

    policy: FinishNoticePolicy
    model: str
    sticky_notices: dict[int, tuple[str, str, str]] = field(default_factory=dict)
    total_completion_tokens: int = 0
    final_turn_served: bool = False

    def _apply_sticky(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = [copy.deepcopy(m) for m in messages]
        for idx, (role, base_hash, notice) in self.sticky_notices.items():
            if (
                idx < len(out)
                and out[idx].get("role") == role
                and _content_base_hash(out[idx].get("content")) == base_hash
            ):
                out[idx] = _append_notice(out[idx], notice)
        return out

    def _attach_notice(
        self, messages: list[dict[str, Any]], raw_messages: list[dict[str, Any]], notice: str
    ) -> list[dict[str, Any]]:
        for idx in range(len(messages) - 1, -1, -1):
            role = messages[idx].get("role")
            if role in ("user", "tool"):
                if idx not in self.sticky_notices:
                    self.sticky_notices[idx] = (role, _content_base_hash(raw_messages[idx].get("content")), notice)
                    messages[idx] = _append_notice(messages[idx], notice)
                return messages
        return messages

    def prepare(self, prompt: Prompt, prompt_tokens: int) -> tuple[Prompt | None, str | None]:
        """Return ``(outgoing_prompt, synthetic_stop_marker)`` for one turn."""
        if self.final_turn_served:
            return None, CAP_MARK

        raw_messages = [dict(m) for m in prompt.messages]
        messages = self._apply_sticky(raw_messages)

        ctx_remaining = self.policy.context_window - prompt_tokens
        if ctx_remaining <= MIN_GENERATION_HEADROOM:
            return None, CAP_MARK

        resp_total = self.policy.response_total_budget
        resp_remaining: int | None = None
        if resp_total is not None:
            resp_remaining = resp_total - self.total_completion_tokens
            if resp_remaining <= MIN_GENERATION_HEADROOM:
                return None, RESPONSE_CAP_MARK

        options = copy.deepcopy(dict(prompt.options))
        requested = int(options.get("max_tokens") or self.policy.max_output_tokens)
        cap = min(requested, self.policy.max_output_tokens, ctx_remaining - 64)

        # Check near-window context trigger.
        ctx_final = ctx_remaining <= self.policy.context_reserve
        ctx_warn = ctx_remaining <= self.policy.context_warn_remaining

        # Check response-budget trigger.
        resp_final = resp_remaining is not None and resp_remaining <= self.policy.response_final_reserve
        resp_warn = (
            self.policy.response_warn_tokens is not None
            and resp_remaining is not None
            and self.total_completion_tokens >= self.policy.response_warn_tokens
        )

        if ctx_final:
            budget = max(MIN_GENERATION_HEADROOM, min(cap, ctx_remaining - 64))
            messages = self._attach_notice(messages, raw_messages, FINISH_FINAL.format(budget=budget))
            cap = budget
            self.final_turn_served = True
        elif resp_final and resp_remaining is not None:
            budget = max(MIN_GENERATION_HEADROOM, min(cap, resp_remaining))
            messages = self._attach_notice(messages, raw_messages, RESPONSE_FINAL.format(budget=budget))
            cap = budget
            self.final_turn_served = True
        elif ctx_warn:
            messages = self._attach_notice(messages, raw_messages, FINISH_WARN.format(remaining=ctx_remaining))
            headroom_before_reserve = ctx_remaining - self.policy.context_reserve
            if headroom_before_reserve >= MIN_GENERATION_HEADROOM:
                cap = min(cap, headroom_before_reserve)
        elif resp_warn and resp_remaining is not None:
            messages = self._attach_notice(messages, raw_messages, RESPONSE_WARN.format(remaining=resp_remaining))
            headroom_before_final = resp_remaining - self.policy.response_final_reserve
            if headroom_before_final >= MIN_GENERATION_HEADROOM:
                cap = min(cap, headroom_before_final)

        if resp_remaining is not None:
            cap = min(cap, max(MIN_GENERATION_HEADROOM, resp_remaining))

        options["max_tokens"] = max(1, int(cap))
        return Prompt(tuple(messages), options), None

    def record_turn(self, turn: ModelTurn) -> None:
        if turn.usage is not None:
            self.total_completion_tokens += int(turn.usage.completion_tokens)
        elif turn.response_token_ids:
            self.total_completion_tokens += len(turn.response_token_ids)


class Phase3PiAgent(PiAgent):
    """PiAgent configured with compaction disabled and stdin instruction delivery."""

    def register_settings_command(self) -> str:
        settings = {
            "compaction": {"enabled": False},
            "httpIdleTimeoutMs": HTTP_IDLE_TIMEOUT_MS,
        }
        serialized = json.dumps(settings, separators=(",", ":"))
        return (
            f"node -e {shlex.quote(REGISTER_SETTINGS_SCRIPT)} "
            f"{shlex.quote(serialized)} "
            f"{shlex.quote(SETTINGS_CONFIG_RELATIVE_PATH)}"
        )

    async def run(self, instruction: str) -> None:
        await self.configure_mcp_servers()
        model_args = f"--provider {PROVIDER} --model {self.options.model} "
        cli_flags = "" if self.options.thinking is None else f"--thinking {self.options.thinking.value} "

        runtime_prelude = f"set -e -o pipefail; {self.register_settings_command()}; "
        staging_dir = await self._create_staging_dir()
        endpoint_file = staging_dir / ENDPOINT_ENV_FILENAME
        instruction_file = staging_dir / INSTRUCTION_FILENAME
        await self._stage_endpoint_env(endpoint_file)
        await self._upload_staged_text(instruction, INSTRUCTION_FILENAME, instruction_file)
        endpoint_path = shlex.quote(str(endpoint_file))
        instruction_path = shlex.quote(str(instruction_file))
        staging_path = shlex.quote(str(staging_dir))
        provider_path = f'"$HOME/{PROVIDER_CONFIG_RELATIVE_PATH}"'
        runtime_prelude = (
            "set -e; "
            f"trap 'rm -rf {staging_path} {provider_path}' EXIT; "
            f"{runtime_prelude}"
            f". {endpoint_path}; {self.register_provider_command()}; rm -f {endpoint_path}; "
        )
        try:
            await self.exec_as_agent(
                command=(
                    f"{runtime_prelude}"
                    f"pi --print --mode json --no-session "
                    f"{model_args}"
                    f"{cli_flags}"
                    f"< {instruction_path} 2>&1 | "
                    f"node -e {shlex.quote(VALIDATE_OUTPUT_SCRIPT)} | "
                    f"stdbuf -oL tee {AGENT_LOGS_DIR}/{OUTPUT_FILENAME}"
                ),
                env={},
            )
        except NonZeroAgentExitCodeError as error:
            error_lines = (error.result.stderr or "").lower().splitlines()
            if AUTHENTICATION_FAILURE_MARKER.lower() in error_lines:
                raise ModelAuthenticationError(
                    "Pi could not authenticate to its model endpoint", result=error.result
                ) from error
            if CONTEXT_LENGTH_FAILURE_MARKER.lower() in error_lines:
                raise ContextLengthExceededError("Pi exceeded the model's served context window") from error
            raise


async def run_phase3_pi(
    options: PiOptions,
    tokenize: PromptTokenizer,
    policy: FinishNoticePolicy,
    context: HarnessContext,
    complete: AgentCompletion,
    *,
    on_agent_finished: Callable[[HarnessContext], Awaitable[None]] | None = None,
) -> None:
    """Run ``Phase3PiAgent`` with exact prompt tokenization and sticky finish notices."""
    instruction = task_instruction(context.task)
    if context.machine is None:
        raise ValueError("Pi requires a task machine")
    agent = Phase3PiAgent(
        options,
        MachineEnvironment(context.machine, context.rollout_id),
        mcp_servers(context.task.environment_requirements.tool_providers),
    )
    budget = StickyFinishBudget(policy=policy, model=options.model)
    completed_turn = False

    async def relayed_complete(prompt: Prompt) -> ModelTurn:
        nonlocal completed_turn
        tok_resp = await tokenize(_tokenization_payload(prompt, options.model))
        tokens = tok_resp.get("tokens") if isinstance(tok_resp, dict) else None
        prompt_tokens = len(tokens) if isinstance(tokens, list) else 0
        outgoing, stop_marker = budget.prepare(prompt, prompt_tokens)
        if outgoing is None:
            return ModelTurn(
                message={"role": "assistant", "content": stop_marker or CAP_MARK},
                stop_reason="stop",
                prompt_token_ids=(),
                response_token_ids=(),
                logprobs=(),
                usage=TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=0),
                metadata={"synthetic_budget_stop": True},
            )
        turn = await complete(outgoing)
        completed_turn = True
        budget.record_turn(turn)
        return turn

    relay = ModelRelay(relayed_complete, tokenize)
    async with serve_model_relay(context.machine, relay, port=options.relay_port):
        await agent.setup()
        if options.setup_timeout is not None:
            context.begin_turn_budget()
        try:
            await agent.run(instruction)
        except (AgentKilledBySignalError, ModelAuthenticationError):
            raise
        except (NonZeroAgentExitCodeError, ContextLengthExceededError) as error:
            if relay.upstream_failure is not None:
                raise relay.upstream_failure from error
            if not completed_turn and isinstance(error, NonZeroAgentExitCodeError):
                if CONNECTION_FAILURE_MARKER in error.result.stderr.splitlines():
                    raise ConnectionError(f"Pi's first model turn failed in transport: {error}") from error
                raise
            logger.warning("Pi failed in attempt %s; grading its work: %s", context.rollout_id, error)
        if on_agent_finished is not None:
            await on_agent_finished(context)


def phase3_pi_harness(
    options: PiOptions,
    tokenize: PromptTokenizer,
    policy: FinishNoticePolicy,
    *,
    on_agent_finished: Callable[[HarnessContext], Awaitable[None]] | None = None,
) -> PiHarness:
    """Construct a ``PiHarness`` using the Phase 3 no-compaction sticky-finish-notice protocol."""

    async def run(context: HarnessContext, complete: AgentCompletion) -> None:
        await run_phase3_pi(options, tokenize, policy, context, complete, on_agent_finished=on_agent_finished)

    return PiHarness(AgentHarness(run, length_stop=LengthStopPolicy.NEW_CONVERSATION, reply_match=ReplyMatch.EXACT))
