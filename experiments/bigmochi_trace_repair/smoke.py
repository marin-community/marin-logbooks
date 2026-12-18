# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Smoke-test the served DeepSeek endpoint from inside its cluster without printing model text."""

import json
import logging

from experiments.bigmochi_trace_repair import common

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[smoke] %(levelname)s %(message)s")
    endpoint = common.read_endpoint()
    logger.info("endpoint model=%s url_len=%d", endpoint.model, len(endpoint.base_url))
    first = common.chat_text(
        endpoint,
        [{"role": "user", "content": "Reply with the single word: ready"}],
        temperature=0.0,
        max_tokens=32,
    )
    logger.info("plain finish=%s content_chars=%d", first["finish_reason"], len(first["content"]))
    second = common.chat_text(
        endpoint,
        [
            {"role": "user", "content": "Name the capital of France."},
            {"role": "assistant", "content": "The capital of France is"},
        ],
        temperature=0.0,
        max_tokens=32,
        continue_final_message=True,
    )
    logger.info("continuation finish=%s content_chars=%d", second["finish_reason"], len(second["content"]))
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a bash command.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    third = common.chat_text(
        endpoint,
        [{"role": "user", "content": "List the current directory."}],
        temperature=0.0,
        max_tokens=128,
        tools=tools,
    )
    logger.info(
        "tools finish=%s calls=%d content_chars=%d",
        third["finish_reason"],
        len(third["tool_calls"]),
        len(third["content"]),
    )
    logger.info("usage %s", json.dumps(third["usage"]))


if __name__ == "__main__":
    main()
