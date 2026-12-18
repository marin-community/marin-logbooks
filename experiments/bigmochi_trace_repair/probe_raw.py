# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Probe the served endpoint and object store for what the raw-completions path needs.

Answers, in one job: which endpoint records resolve, whether /tokenize and /v1/completions accept
chat-rendered prompts, what DeepSeek's thinking boundary tokens are, and whether a DeepSeek tokenizer
copy already exists in object storage. Prints only short, token-safe lines.
"""

import json
import logging
import urllib.error
import urllib.request

from rigging.filesystem.storage_path import StoragePath

from experiments.bigmochi_trace_repair import common

logger = logging.getLogger(__name__)


def get(endpoint: common.Endpoint, path: str) -> tuple[int, str]:
    url = f"{endpoint.base_url.rstrip('/')}{path}"
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.status, response.read().decode()[:4000]
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode(errors="replace")[:400]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[probe] %(levelname)s %(message)s")
    endpoints = common.read_endpoints()
    logger.info("endpoints resolved: %d", len(endpoints))
    endpoint = endpoints[0]
    logger.info("using base_url=%s", endpoint.base_url)

    # Object store: is a DeepSeek tokenizer already published?
    for url in (
        f"{common.OUTPUT}/tokenizer/",
        f"{common.OUTPUT}/deepseek-tokenizer/",
        f"{common.OUTPUT}/serving/",
    ):
        try:
            names = sorted(str(path) for path in StoragePath(url).glob("*"))
            logger.info("store %s -> %d entries", url, len(names))
            for name in names[:12]:
                logger.info("  %s", name.rsplit("/", 1)[-1])
        except Exception as error:
            logger.info("store %s -> %s", url, type(error).__name__)

    # Server surface: which render-related routes exist?
    for path in ("/v1/models", "/tokenize", "/server_info"):
        status, body = get(endpoint, path)
        logger.info("GET %s -> %d len=%d", path, status, len(body))

    # The think boundary tokens, from a tiny live generation. Print names only.
    body = json.dumps(
        {
            "model": endpoint.model,
            "messages": [{"role": "user", "content": "Reply ready."}],
            "max_tokens": 8,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": True},
            "return_token_ids": True,
        }
    ).encode()
    request = urllib.request.Request(
        f"{endpoint.base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError as error:
        logger.info("chat probe failed: %d %s", error.code, error.read().decode(errors="replace")[:400])
        return
    choice = payload["choices"][0]
    logger.info(
        "chat probe finish=%s content_chars=%d reasoning_chars=%d",
        choice.get("finish_reason"),
        len(choice["message"].get("content") or ""),
        len(choice["message"].get("reasoning_content") or ""),
    )
    token_ids = choice.get("token_ids") or []
    logger.info("chat probe completion token_ids=%s", token_ids[:8])


if __name__ == "__main__":
    main()
