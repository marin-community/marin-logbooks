# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer download and token reconstruction helpers for Mochi SFT2 FineStore evals."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from transformers import AutoTokenizer

MOCHI_SFT2_HF_S3 = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"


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


def extract_tokens_from_blob(raw_obj: dict[str, Any]) -> tuple[list[int], list[int], list[dict[str, Any]] | None]:
    convs = raw_obj.get("conversations") or []
    if not convs:
        return [], [], None
    conv = convs[-1]
    p_ids = conv.get("prompt_token_ids") or []
    r_ids = conv.get("response_token_ids") or []
    messages = conv.get("messages")
    if (not p_ids or not r_ids) and conv.get("steps"):
        step0 = conv["steps"][0]
        turn = step0.get("turn") or {}
        if not p_ids:
            p_ids = turn.get("prompt_token_ids") or []
        if not r_ids:
            r_ids = turn.get("response_token_ids") or []
    return list(p_ids), list(r_ids), messages


def reconstruct_tokens(
    tokenizer: Any,
    sample: dict[str, Any],
    raw_obj: dict[str, Any] | None,
) -> tuple[list[int], list[int], str, str]:
    """Return (prompt_ids, response_ids, source_tag, raw_resp_text)."""
    prompt_messages = sample.get("prompt_messages") or []
    if not prompt_messages and sample.get("prompt_text"):
        prompt_messages = [{"role": "user", "content": str(sample["prompt_text"])}]

    resp_text = ""
    if raw_obj is not None:
        convs = raw_obj.get("conversations") or []
        if convs and convs[-1].get("steps"):
            turn = (convs[-1]["steps"][0] or {}).get("turn") or {}
            raw_msg = (turn.get("metadata") or {}).get("evaluation_raw_message") or turn.get("message") or {}
            if isinstance(raw_msg, dict):
                reasoning = raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or ""
                content = raw_msg.get("content") or ""
                if reasoning and content:
                    resp_text = f"<think>\n{reasoning}\n</think>\n{content}"
                elif reasoning:
                    resp_text = f"<think>\n{reasoning}"
                else:
                    resp_text = content
        p_ids, r_ids, blob_msgs = extract_tokens_from_blob(raw_obj)
        if not prompt_messages and blob_msgs:
            prompt_messages = [m for m in blob_msgs if m.get("role") != "assistant"]
        if p_ids and r_ids:
            if not resp_text:
                resp_text = str(sample.get("output") or "")
            return p_ids, r_ids, "exact_rollout", resp_text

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
            prompt_ids = [int(t) for t in rendered]
        except Exception:
            prompt_text = "\n\n".join(str(m.get("content") or "") for m in prompt_messages)
            prompt_ids = [int(t) for t in tokenizer(prompt_text, add_special_tokens=True)["input_ids"]]
    else:
        prompt_ids = [int(t) for t in tokenizer(str(sample.get("prompt_text") or ""), add_special_tokens=True)["input_ids"]]

    if not resp_text:
        resp_text = str(sample.get("output") or "")
    resp_ids = [int(t) for t in tokenizer(resp_text, add_special_tokens=False)["input_ids"]]
    return prompt_ids, resp_ids, "retokenized", resp_text
