# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Assemble repaired attempts into training records with Mochi token IDs.

The kept prefix is the recorded prompt and response tokens up to the cut, unchanged. The new suffix is
the repaired remainder of the turn and everything after it, tokenized with the Mochi tokenizer. Before a
record is emitted, the recorded prompt is re-rendered from the same messages and chat-template options and
must reproduce the recorded prompt tokens, so the new text sits in the format the recording used.
"""

import argparse
import gzip
import json
import logging
from typing import Any

from experiments.bigmochi_trace_repair import common

logger = logging.getLogger(__name__)

ASSEMBLED = f"{common.OUTPUT}/assembled"
END_TURN = "<|eot_id|>"
ASSISTANT_HEADER = "<|start_header_id|>assistant<|end_header_id|>\n"


def _rows(url_glob: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(str(path) for path in common.StoragePath(url_glob).glob()):
        with common.StoragePath(path).open("rb") as handle:
            for line in gzip.decompress(handle.read()).decode().splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def render(
    messages: list[dict[str, Any]],
    options: dict[str, Any],
    *,
    add_generation_prompt: bool,
) -> list[int]:
    """Render with the recording chat template and return the token IDs."""
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
        "return_dict": False,
        "enable_thinking": True,
    }
    if options.get("tools"):
        kwargs["tools"] = options["tools"]
    for key, value in (options.get("chat_template_kwargs") or {}).items():
        if key in {"enable_thinking", "custom_instructions", "reasoning_effort"}:
            kwargs[key] = value
    return list(common.mochi_hf_tokenizer().apply_chat_template(messages, **kwargs))


def wire(entry: dict[str, Any]) -> dict[str, Any]:
    """One recorded message in chat wire format, content verbatim."""
    role = entry.get("role")
    if role == "assistant":
        message: dict[str, Any] = {"role": "assistant", "content": entry.get("content") or ""}
        calls = entry.get("tool_calls") or []
        if calls:
            message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments_json"]},
                }
                for call in calls
            ]
        return message
    if role == "tool":
        return {"role": "tool", "tool_call_id": entry.get("tool_call_id"), "content": entry.get("content") or ""}
    return {"role": role or "user", "content": entry.get("content") or entry.get("content_json") or ""}


def token_offset(tokens: list[int], char_offset: int, served: str) -> int:
    """The number of tokens whose decoded text ends at ``char_offset`` in ``served``."""
    target = served[:char_offset]
    best = 0
    low, high = 0, len(tokens)
    while low <= high:
        middle = (low + high) // 2
        decoded = common.decode(tokens[:middle], skip_special_tokens=False)
        if len(decoded) <= char_offset:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    for offset in range(max(0, best - 2), min(len(tokens), best + 3) + 1):
        decoded = common.decode(tokens[:offset], skip_special_tokens=False)
        if decoded == target or decoded.rstrip() == target.rstrip():
            return offset
        if decoded and target.startswith(decoded):
            best = offset
    return best


def clean(text: str) -> str:
    """Remove reasoning markers a generated segment carried into its own text."""
    for marker in (common.START_THINK, common.END_THINK, "[[start_think]]", "[[end_think]]"):
        text = text.replace(marker, "")
    return text.strip()


def thinking_text(repair: dict[str, Any]) -> str:
    payload = repair.get("tail") or {}
    reasoning = clean(payload.get("reasoning") or "")
    rewrite = clean(repair.get("rewrite") or "")
    return f"{rewrite}\n\n{reasoning}" if reasoning else rewrite


def body_text(message: dict[str, Any]) -> str:
    """One message as the chat template renders it, without the BOS token or the role header."""
    tokenizer = common.mochi_hf_tokenizer()
    text = tokenizer.apply_chat_template([_template_message(message)], tokenize=False, add_generation_prompt=False)
    text = text.replace(tokenizer.bos_token or "", "", 1)
    marker = "<|end_header_id|>\n"
    index = text.find(marker)
    return text[index + len(marker) :] if index >= 0 else text


def _template_message(message: dict[str, Any]) -> dict[str, Any]:
    role = message.get("role")
    if role == "assistant":
        rendered: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
        if message.get("tool_calls"):
            rendered["tool_calls"] = [
                {"function": {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}}
                for call in message["tool_calls"]
            ]
        return rendered
    if role == "tool":
        return {"role": "tool", "content": message.get("content") or "", "tool_call_id": message.get("tool_call_id")}
    return {"role": role or "user", "content": message.get("content") or ""}


def new_suffix_text(repair: dict[str, Any], cut_turn: int) -> str:
    """Everything after the cut: repaired reasoning, the rest of its turn, and every later message."""
    appended = repair["messages"][cut_turn:]
    if not appended:
        raise ValueError("no repaired messages")
    pieces = [thinking_text(repair), common.END_THINK, body_text(appended[0])]
    for message in appended[1:]:
        pieces.append(body_text(message))
    return "".join(pieces)


def full_messages(repair: dict[str, Any], conversation: list[dict[str, Any]], cut_turn: int) -> list[dict[str, Any]]:
    """The repaired conversation with the whole assistant turn: kept thinking, rewrite, reasoning, answer."""
    prefix = [dict(entry) for entry in repair["messages"][:cut_turn]]
    appended = repair["messages"][cut_turn:]
    payload = repair.get("tail") or {}
    kept = (repair["cut"].get("served_text") or "")[: effective_offset(repair["cut"])]
    reasoning = thinking_text(repair)
    body = kept + reasoning + common.END_THINK + clean(payload.get("text") or "")
    first = dict(appended[0]) if appended else {"role": "assistant", "content": ""}
    first["content"] = body
    return [*prefix, first, *[dict(message) for message in appended[1:]]]


def trace_text(messages: list[dict[str, Any]]) -> str:
    """A readable transcript of the repaired conversation, for review."""
    lines = []
    for message in messages:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "assistant":
            thinking = ""
            start = content.find(common.START_THINK)
            if start >= 0:
                body = content[start + len(common.START_THINK) :]
                end = body.find(common.END_THINK)
                thinking = body[:end] if end >= 0 else body
                content = body[end + len(common.END_THINK) :] if end >= 0 else ""
            lines.append("[assistant]")
            if thinking:
                lines.append("(thinking)")
                lines.append(thinking)
                lines.append("(/thinking)")
            if content:
                lines.append(content)
            for call in message.get("tool_calls") or []:
                lines.append(f"(tool call {call['function']['name']}: {call['function']['arguments']})")
        elif role == "tool":
            lines.append("[tool result]")
            lines.append(content)
        else:
            lines.append(f"[{role}]")
            lines.append(content)
    return "\n".join(lines)


def effective_offset(cut: dict[str, Any]) -> int:
    """Snap a cut that landed after the thinking closed back to the close marker.

    The repaired reasoning belongs inside the thinking span; a cut in the visible answer would leave the
    original thinking intact and append a second span.
    """
    served = cut.get("served_text") or ""
    offset = int(cut["char_offset"])
    close = served.find(common.END_THINK)
    if close >= 0 and offset > close:
        return close
    return offset


def assemble_one(extracted: dict[str, Any], repair: dict[str, Any]) -> dict[str, Any]:
    attempt = extracted["attempt"]
    if repair.get("status") != "running":
        return {"rollout_id": attempt["rollout_id"], "assembly": "skipped", "reason": f"status={repair.get('status')}"}
    conversation = extracted["conversations"][-1]["messages"]
    cut = repair["cut"]
    turn = cut["turn"]
    generation = conversation[turn].get("generation") or {}
    response = generation.get("response_token_ids") or []
    prompt = generation.get("prompt_token_ids") or []
    options = json.loads(generation.get("request_options_json") or "{}")
    rendered_prompt = render([wire(entry) for entry in conversation[:turn]], options, add_generation_prompt=True)
    if rendered_prompt != prompt:
        divergence = next(
            (i for i, (a, b) in enumerate(zip(rendered_prompt, prompt)) if a != b),
            min(len(rendered_prompt), len(prompt)),
        )
        return {
            "rollout_id": attempt["rollout_id"],
            "assembly": "mismatch",
            "reason": f"re-rendered prompt diverges at token {divergence} of {len(prompt)}",
            "divergence": divergence,
            "recorded_prompt_tokens": len(prompt),
            "rendered_prompt_tokens": len(rendered_prompt),
        }
    char_offset = int(cut["char_offset"])
    served = cut.get("served_text") or ""
    close = served.find(common.END_THINK)
    if close >= 0 and char_offset > close:
        return {
            "rollout_id": attempt["rollout_id"],
            "assembly": "rejected",
            "reason": "cut sits after the thinking closed",
        }
    offset = token_offset(response, char_offset, served)
    if offset <= 0 or offset >= len(response):
        return {"rollout_id": attempt["rollout_id"], "assembly": "skipped", "reason": "cut outside response tokens"}
    kept = [*prompt, *response[:offset]]
    suffix = common.tokenize(new_suffix_text(repair, turn))
    return {
        "rollout_id": attempt["rollout_id"],
        "assembly": "joined",
        "task_id": attempt["task_id"],
        "family": attempt["family"],
        "run": attempt["run"],
        "step": attempt["step"],
        "attempt_id": attempt["attempt_id"],
        "group_id": attempt["group_id"],
        "repetition_index": attempt["repetition_index"],
        "retry_index": attempt["retry_index"],
        "cut": {
            "turn": turn,
            "char_offset": char_offset,
            "token_offset": offset,
            "failure_type": cut["failure_type"],
            "quote": cut["quote"],
            "analysis": cut["analysis"],
        },
        "prompt_token_ids": kept,
        "response_token_ids": suffix,
        "new_token_start": len(kept),
        "messages": full_messages(repair, conversation, turn),
        "trace_text": trace_text(full_messages(repair, conversation, turn)),
        "grade": repair.get("grade"),
        "rewrite": repair.get("rewrite"),
        "locate": repair.get("locate"),
        "model": repair.get("model"),
        "prompt_versions": repair.get("prompt_versions"),
        "steering": repair.get("steering"),
        "retries_used": repair.get("retries_used"),
        "original": {
            "reward": attempt["reward"],
            "stop_reason": attempt["stop_reason"],
            "failure_kind": attempt["failure_kind"],
            "error_type": attempt["error_type"],
        },
    }


def identity(family: str, limit: int) -> None:
    """Re-render each recorded prompt and compare with its recorded tokens."""
    rows = _rows(f"{common.EXTRACT}/{family}/*.jsonl.gz")
    for row in rows[: limit or None]:
        conversation = row["conversations"][-1]["messages"]
        assistants = [index for index, entry in enumerate(conversation) if entry.get("role") == "assistant"]
        if not assistants:
            logger.info("row %s has no assistant turn", row["attempt"]["rollout_id"][:12])
            continue
        turn = assistants[-1]
        generation = conversation[turn].get("generation") or {}
        prompt = generation.get("prompt_token_ids") or []
        options = json.loads(generation.get("request_options_json") or "{}")
        rendered = render([wire(entry) for entry in conversation[:turn]], options, add_generation_prompt=True)
        same = rendered == prompt
        divergence = (
            next((i for i, (a, b) in enumerate(zip(rendered, prompt)) if a != b), min(len(rendered), len(prompt)))
            if not same
            else None
        )
        logger.info(
            "row %s turn=%d options=%s recorded=%d rendered=%d same=%s divergence=%s",
            row["attempt"]["rollout_id"][:12],
            turn,
            sorted(options),
            len(prompt),
            len(rendered),
            same,
            divergence,
        )
        if not same and divergence is not None:
            logger.info("recorded at divergence: %r", prompt[max(0, divergence - 4) : divergence + 6])
            logger.info("rendered at divergence: %r", rendered[max(0, divergence - 4) : divergence + 6])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[assemble] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--identity", action="store_true")
    args = parser.parse_args()
    if args.identity:
        identity(args.family, args.limit)
        return

    extracted = {row["attempt"]["rollout_id"]: row for row in _rows(f"{common.EXTRACT}/{args.family}/*.jsonl.gz")}
    repaired = _rows(f"{common.OUTPUT}/repaired/{args.version}/{args.family}/*.jsonl.gz")
    logger.info("family=%s extracted=%d repaired=%d", args.family, len(extracted), len(repaired))
    rows = []
    for repair in repaired:
        row = extracted.get(repair["rollout_id"])
        if row is None:
            rows.append({"rollout_id": repair["rollout_id"], "assembly": "skipped", "reason": "no extraction"})
            continue
        try:
            rows.append(assemble_one(row, repair))
        except Exception as error:
            rows.append(
                {"rollout_id": repair["rollout_id"], "assembly": "error", "reason": f"{type(error).__name__}: {error}"}
            )
    joined = [row for row in rows if row["assembly"] == "joined"]
    grades = {}
    for row in joined:
        grade = row.get("grade") or {}
        key = str(grade.get("status"))
        grades[key] = grades.get(key, 0) + 1
    logger.info("joined=%d of %d grades=%s", len(joined), len(rows), grades)
    target = f"{common.OUTPUT}/assembled/{args.version}/{args.family}.jsonl.gz"
    common.StoragePath(target).write_bytes(gzip.compress("\n".join(json.dumps(row) for row in rows).encode()))
    logger.info("wrote %s", target)


if __name__ == "__main__":
    main()
