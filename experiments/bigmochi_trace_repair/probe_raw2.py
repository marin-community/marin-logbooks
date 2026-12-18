# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Find the DeepSeek tokenizer snapshot in the serving cache, publish it, and test /v1/completions."""

import json
import logging
import os
import urllib.request

from rigging.filesystem.storage_path import StoragePath

from experiments.bigmochi_trace_repair import common

logger = logging.getLogger(__name__)

SLUG = "deepseek-ai_DeepSeek-V4.1-Flash-1017_08c8657f02291e11b6f6b63e0e16014f8e748518-b03807acf082f0b0"
PUBLISH = os.environ.get("TRACE_REPAIR_INPUT_ROOT", "trace-repair-data/input") + "/deepseek-tokenizer"
SERVE_CACHE = os.environ.get("TRACE_REPAIR_SERVE_CACHE", "trace-repair-data/serve-cache")
FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")


def find_snapshot() -> str | None:
    prefixes = sorted(
        str(path) for path in StoragePath(f"{SERVE_CACHE}/ttl=*/quick-serve-models/").glob() if SLUG in str(path)
    )
    for directory in prefixes:
        files = sorted(str(path) for path in StoragePath(f"{directory}/*").glob())
        logger.info("cache dir %s files=%d", directory.rsplit("/", 2)[-2], len(files))
        present = {name.rsplit("/", 1)[-1] for name in files}
        logger.info(
            "tokenizer files present: %s", sorted(name for name in present if "token" in name or "template" in name)
        )
        if all(name in present for name in FILES[:2]):
            return directory
    return None


def publish(directory: str) -> None:
    target = StoragePath(PUBLISH)
    target.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        source = StoragePath(f"{directory}/{name}")
        if not source.isfile():
            logger.info("absent in snapshot: %s", name)
            continue
        (target / name).write_bytes(source.read_bytes())
        logger.info("published %s bytes=%d", name, len(source.read_bytes()))


def completions_probe(endpoint: common.Endpoint) -> None:
    body = json.dumps(
        {
            "model": endpoint.model,
            "prompt": "The first five primes are 2, 3,",
            "max_tokens": 12,
            "temperature": 0.0,
            "skip_special_tokens": False,
            "return_token_ids": True,
        }
    ).encode()
    request = urllib.request.Request(
        f"{endpoint.base_url.rstrip('/')}/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = json.loads(response.read())
    choice = payload["choices"][0]
    logger.info(
        "completions probe finish=%s text_chars=%d ids=%s",
        choice.get("finish_reason"),
        len(choice.get("text") or ""),
        (choice.get("token_ids") or [])[:12],
    )
    logger.info("completions probe usage=%s", json.dumps(payload.get("usage") or {}))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[probe2] %(levelname)s %(message)s")
    directory = find_snapshot()
    if directory:
        publish(directory)
    else:
        logger.info("no matching local serving snapshot found")
    endpoint = common.read_endpoints()[0]
    completions_probe(endpoint)


if __name__ == "__main__":
    main()
