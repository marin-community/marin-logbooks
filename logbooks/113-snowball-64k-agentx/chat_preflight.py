# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check an OpenAI chat stream before starting a timed AgentX run."""

import argparse
import json
from collections.abc import Iterable
from urllib.parse import urlsplit

import httpx


def validate_chat_stream(lines: Iterable[str]) -> None:
    """Require a single finished choice before the stream terminator."""
    finished = False
    for line in lines:
        if not line.startswith("data:"):
            continue
        payload = line.removeprefix("data:").strip()
        if payload == "[DONE]":
            if finished:
                return
            break
        event = json.loads(payload)
        if "error" in event:
            raise RuntimeError("Chat preflight returned a stream error")
        choices = event["choices"]
        if not choices:
            continue  # An optional usage chunk can follow the final choice.
        if finished or len(choices) != 1 or choices[0]["index"] != 0:
            raise RuntimeError("Unexpected chat preflight choice")
        finished = bool(choices[0].get("finish_reason"))
    raise RuntimeError("Chat preflight did not complete its requested stream")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, help="Server root URL without /v1")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    url = urlsplit(args.server)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None or url.query or url.fragment:
        parser.error("Use an HTTP server root without credentials, query or fragment")
    request = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Reply with one short greeting."}],
        "max_completion_tokens": 2,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with httpx.stream("POST", f"{args.server.rstrip('/')}/v1/chat/completions", json=request, timeout=180) as response:
        response.raise_for_status()
        validate_chat_stream(response.iter_lines())


if __name__ == "__main__":
    main()
