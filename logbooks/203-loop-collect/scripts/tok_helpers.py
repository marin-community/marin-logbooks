# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer download and multi-turn token/logprob extraction helpers for Mochi traces."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from transformers import AutoTokenizer

MOCHI_SFT2_HF_S3 = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"
MIN_PRE_ONSET_TOKENS = 256
MAX_REPLAY_TOKENS = 24576
POST_ONSET_REPLAY_TOKENS = 1024


@dataclass(frozen=True)
class ExtractedTurn:
    turn_idx: int
    prompt_ids: list[int]
    response_ids: list[int]
    prompt_text: str
    response_text: str
    stop_reason: str
    has_native_token_ids: bool
    has_logprobs: bool
    logprobs: list[float] | None


def download_tokenizer(hf_s3_dir: str, local_dir: Path) -> Any:
    """Download only tokenizer files from the in-region S3 checkpoint directory."""
    local_dir.mkdir(parents=True, exist_ok=True)
    fs, base = fs_factory.url_to_fs(hf_s3_dir.rstrip("/"))
    tok_files = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    )
    for fname in tok_files:
        remote = f"{base}/{fname}"
        if fs.exists(remote):
            with fs.open(remote, "rb") as src, open(local_dir / fname, "wb") as dst:
                dst.write(src.read())
    return AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True)


def _format_assistant_message(raw_msg: Any) -> str:
    if not isinstance(raw_msg, Mapping):
        return ""
    reasoning = raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or ""
    content = raw_msg.get("content") or ""
    if reasoning and content:
        return f"<think>\n{reasoning}\n</think>\n{content}"
    if reasoning:
        return f"<think>\n{reasoning}"
    return str(content)


def _render_prompt_ids(tokenizer: Any, prompt_messages: list[dict[str, Any]], prompt_text: str) -> list[int]:
    if prompt_messages:
        try:
            rendered = tokenizer.apply_chat_template(
                prompt_messages,
                add_generation_prompt=True,
                enable_thinking=True,
                tokenize=True,
            )
            if isinstance(rendered, Mapping) or hasattr(rendered, "input_ids"):
                rendered = rendered["input_ids"]
            return [int(t) for t in rendered]
        except Exception:
            joined = "\n\n".join(str(m.get("content") or "") for m in prompt_messages)
            return [int(t) for t in tokenizer(joined, add_special_tokens=True)["input_ids"]]
    if prompt_text:
        return [int(t) for t in tokenizer(prompt_text, add_special_tokens=True)["input_ids"]]
    return []


def _extract_turn_logprobs(obj: Mapping[str, Any]) -> list[float] | None:
    for key in ("logprobs", "token_logprobs", "response_logprobs"):
        val = obj.get(key)
        if isinstance(val, list) and val:
            try:
                return [float(x) for x in val]
            except (TypeError, ValueError):
                return None
    return None


def extract_finestore_turns(
    tokenizer: Any,
    sample: Mapping[str, Any],
    raw_obj: Mapping[str, Any] | None,
    attempt_stop_reason: str,
) -> list[ExtractedTurn]:
    """Extract all assistant turns from a FineStore eval sample + raw blob (single-turn & multi-turn)."""
    base_prompt_msgs = list(sample.get("prompt_messages") or [])
    base_prompt_text = str(sample.get("prompt_text") or "")
    if not base_prompt_msgs and base_prompt_text:
        base_prompt_msgs = [{"role": "user", "content": base_prompt_text}]

    turns: list[ExtractedTurn] = []
    if isinstance(raw_obj, Mapping):
        convs = raw_obj.get("conversations") or []
        if convs:
            conv = convs[-1]
            steps = conv.get("steps") or []
            conv_msgs = conv.get("messages") or []
            if not base_prompt_msgs and conv_msgs:
                base_prompt_msgs = [m for m in conv_msgs if m.get("role") != "assistant"]
            if not base_prompt_text and base_prompt_msgs:
                base_prompt_text = "\n\n".join(str(m.get("content") or "") for m in base_prompt_msgs)

            if steps:
                history_msgs = list(base_prompt_msgs)
                for step_i, step in enumerate(steps):
                    if not isinstance(step, Mapping):
                        continue
                    turn = step.get("turn") or {}
                    if not isinstance(turn, Mapping):
                        continue
                    meta = turn.get("metadata") or {}
                    raw_msg = meta.get("evaluation_raw_message") or turn.get("message") or {}
                    resp_text = _format_assistant_message(raw_msg)
                    p_ids = list(turn.get("prompt_token_ids") or ([] if step_i > 0 else (conv.get("prompt_token_ids") or [])))
                    r_ids = list(turn.get("response_token_ids") or ([] if step_i > 0 else (conv.get("response_token_ids") or [])))
                    lps = _extract_turn_logprobs(turn) or (_extract_turn_logprobs(conv) if step_i == 0 else None)
                    stop_r = str(turn.get("stop_reason") or turn.get("finish_reason") or attempt_stop_reason or "unknown")
                    has_native = bool(r_ids)

                    if not resp_text and not r_ids:
                        continue
                    if not r_ids and resp_text:
                        r_ids = [int(t) for t in tokenizer(resp_text, add_special_tokens=False)["input_ids"]]
                    if not resp_text and r_ids:
                        resp_text = tokenizer.decode(r_ids, skip_special_tokens=False)
                    if not p_ids:
                        p_ids = _render_prompt_ids(tokenizer, history_msgs, base_prompt_text)

                    turn_prompt_text = "\n\n".join(
                        f"[{m.get('role', 'user')}] {str(m.get('content') or '')}" for m in history_msgs
                    )[:8000]
                    turns.append(
                        ExtractedTurn(
                            turn_idx=step_i,
                            prompt_ids=[int(t) for t in p_ids],
                            response_ids=[int(t) for t in r_ids],
                            prompt_text=turn_prompt_text,
                            response_text=resp_text,
                            stop_reason=stop_r,
                            has_native_token_ids=has_native,
                            has_logprobs=bool(lps),
                            logprobs=lps,
                        )
                    )
                    if isinstance(raw_msg, Mapping) and raw_msg.get("content"):
                        history_msgs.append({"role": "assistant", "content": str(raw_msg.get("content"))})
                    obs = step.get("observation") or step.get("tool_response") or step.get("user_message")
                    if isinstance(obs, Mapping) and obs.get("content"):
                        history_msgs.append({"role": str(obs.get("role", "user")), "content": str(obs.get("content"))})
                    elif isinstance(obs, str) and obs:
                        history_msgs.append({"role": "user", "content": obs})
                if turns:
                    return turns

            # Fallback: conversation-level token IDs or assistant messages without steps
            p_ids = list(conv.get("prompt_token_ids") or [])
            r_ids = list(conv.get("response_token_ids") or [])
            lps = _extract_turn_logprobs(conv)
            if r_ids:
                resp_text = str(sample.get("output") or "") or tokenizer.decode(r_ids, skip_special_tokens=False)
                if not p_ids:
                    p_ids = _render_prompt_ids(tokenizer, base_prompt_msgs, base_prompt_text)
                return [
                    ExtractedTurn(
                        turn_idx=0,
                        prompt_ids=[int(t) for t in p_ids],
                        response_ids=[int(t) for t in r_ids],
                        prompt_text=base_prompt_text[:8000],
                        response_text=resp_text,
                        stop_reason=attempt_stop_reason or "unknown",
                        has_native_token_ids=True,
                        has_logprobs=bool(lps),
                        logprobs=lps,
                    )
                ]

    # Single-turn fallback from sample table
    resp_text = str(sample.get("output") or "")
    native_r = list(sample.get("response_token_ids") or [])
    if not resp_text and not native_r:
        return []
    has_native = bool(native_r)
    r_ids = [int(t) for t in native_r] if native_r else [int(t) for t in tokenizer(resp_text, add_special_tokens=False)["input_ids"]]
    if not resp_text:
        resp_text = tokenizer.decode(r_ids, skip_special_tokens=False)
    p_ids = _render_prompt_ids(tokenizer, base_prompt_msgs, base_prompt_text)
    return [
        ExtractedTurn(
            turn_idx=0,
            prompt_ids=p_ids,
            response_ids=r_ids,
            prompt_text=base_prompt_text[:8000],
            response_text=resp_text,
            stop_reason=attempt_stop_reason or str(sample.get("finish_reason") or "unknown"),
            has_native_token_ids=has_native,
            has_logprobs=False,
            logprobs=None,
        )
    ]


def build_pre_onset_and_replay(
    tokenizer: Any,
    prompt_ids: list[int],
    resp_ids: list[int],
    resp_text: str,
    onset_tok: int | None,
    period_tok: int | None,
    jais_hit: Mapping[str, Any],
    *,
    min_pre_tokens: int = MIN_PRE_ONSET_TOKENS,
    max_replay_tokens: int = MAX_REPLAY_TOKENS,
    post_onset_tokens: int = POST_ONSET_REPLAY_TOKENS,
) -> dict[str, Any]:
    """Build >=256-token pre-onset window, loop span, and bounded SFT2 replay token IDs.

    Guarantees at least `min_pre_tokens` tokens of context immediately preceding onset (borrowing
    from the tail of `prompt_ids` if `onset_tok < min_pre_tokens`) whenever the combined sequence
    has at least `min_pre_tokens` tokens before onset.
    """
    if onset_tok is not None:
        resp_pre = resp_ids[max(0, onset_tok - min_pre_tokens) : onset_tok]
        if len(resp_pre) < min_pre_tokens and prompt_ids:
            need = min_pre_tokens - len(resp_pre)
            pre_ids = prompt_ids[-need:] + resp_pre
        else:
            pre_ids = resp_pre
        pre_text = tokenizer.decode(pre_ids, skip_special_tokens=False)

        span_len = min(max((period_tok or 64) * 2, 128), 1024)
        span_ids = resp_ids[onset_tok : min(len(resp_ids), onset_tok + span_len)]
        span_text = tokenizer.decode(span_ids, skip_special_tokens=False)
        unit_ids = resp_ids[onset_tok : min(len(resp_ids), onset_tok + min(period_tok or 64, 256))]
        unit_text = tokenizer.decode(unit_ids, skip_special_tokens=False)

        replay_resp_end = min(len(resp_ids), onset_tok + post_onset_tokens)
    else:
        c_on = int(jais_hit.get("onset") or 0)
        c_per = int(jais_hit.get("period") or 64)
        prefix_toks = [int(t) for t in tokenizer(resp_text[:c_on], add_special_tokens=False)["input_ids"]] if c_on > 0 else []
        approx_onset_tok = min(len(resp_ids), len(prefix_toks))
        resp_pre = resp_ids[max(0, approx_onset_tok - min_pre_tokens) : approx_onset_tok]
        if len(resp_pre) < min_pre_tokens and prompt_ids:
            need = min_pre_tokens - len(resp_pre)
            pre_ids = prompt_ids[-need:] + resp_pre
        else:
            pre_ids = resp_pre
        pre_text = tokenizer.decode(pre_ids, skip_special_tokens=False)
        span_text = resp_text[c_on : c_on + min(c_per * 4, 2400)]
        unit_text = resp_text[c_on : c_on + min(c_per, 1024)]
        replay_resp_end = min(len(resp_ids), approx_onset_tok + post_onset_tokens)

    # Center bounded replay_token_ids so onset is ALWAYS preserved inside max_replay_tokens!
    resp_slice = resp_ids[:replay_resp_end]
    if len(prompt_ids) + len(resp_slice) <= max_replay_tokens:
        replay_prompt = prompt_ids
        replay_resp = resp_slice
        replay_onset_offset = onset_tok
    else:
        # Keep full response tail up to onset + post_onset_tokens if it fits, else trim oldest response
        budget_for_resp = min(len(resp_slice), max_replay_tokens - min(len(prompt_ids), 4096))
        trim_resp = len(resp_slice) - budget_for_resp
        replay_resp = resp_slice[trim_resp:]
        budget_for_prompt = max_replay_tokens - len(replay_resp)
        replay_prompt = prompt_ids[-budget_for_prompt:] if budget_for_prompt > 0 else []
        replay_onset_offset = (onset_tok - trim_resp) if onset_tok is not None else None

    full_toks = replay_prompt + replay_resp
    return {
        "pre_onset_token_ids": pre_ids,
        "pre_onset_n_tokens": len(pre_ids),
        "pre_onset_window": pre_text,
        "loop_span": span_text,
        "unit_text": unit_text,
        "replay_prompt_len": len(replay_prompt),
        "replay_onset_resp_offset": replay_onset_offset,
        "replay_token_ids": full_toks,
    }
