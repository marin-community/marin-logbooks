# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Snowball checkpoint and prompt conventions."""

MODEL = "s3://marin-rno2a/models/open-athena--Grug-67B-A2B-Datakit-SFT-262K-2026.09.21"
MODEL_REVISION = "fe666478454e79fe6027a0bab0388d9abd68f51a"
NAME = "snowball"
MAX_NEW = 12288
CONTEXT = 24576


def prompt(tokenizer, text: str, *, thinking: bool = True) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    return tokenizer.encode(rendered, add_special_tokens=False)
