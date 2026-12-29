# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""How often a checkpoint writes a usable tool call where the held-out conversation has one.

A prompt is a held-out conversation cut just before an assistant turn that calls a tool. A reply is usable
when it closes its call, the call is JSON, it names an offered tool, and it gives the required arguments.
"""

import argparse
import concurrent.futures
import json
import logging
import re
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from levanter.compat.hf_checkpoints import load_tokenizer
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.log_setup import configure_logging

from experiments.reap.held_out import GEOMETRY, checkpoint_server
from experiments.reap.server import TOKENIZER, Server, result

PROMPTS = 256
REPLY_TOKENS = 8192
HEADER_START, HEADER_END, TURN_END, MESSAGE_END, CALL_START = 128006, 128007, 128009, 128008, 128005
CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
TOOLS = re.compile(r"<tools>(.*?)</tools>", re.DOTALL)


def tool_schemas(system: str) -> dict[str, list[str]]:
    """The required arguments of every tool the system turn offers."""
    schemas, text, decoder = {}, max(TOOLS.findall(system), key=len, default=""), json.JSONDecoder()
    position = 0
    while (start := text.find("{", position)) >= 0:
        tool, position = decoder.raw_decode(text, start)
        tool = tool.get("function", tool)
        schemas[tool["name"]] = (tool.get("parameters") or {}).get("required") or []
    return schemas


def grade(reply: str, schemas: dict[str, list[str]]) -> str:
    """``usable``, or the first thing wrong with the reply's first tool call."""
    if "<tool_call>" not in reply:
        return "no call"
    if (match := CALL.search(reply)) is None:
        return "call not closed"
    try:
        call = json.loads(match[1])
    except json.JSONDecodeError:
        return "not JSON"
    if not isinstance(call, dict) or call.get("name") not in schemas:
        return "unknown tool"
    arguments = call.get("arguments")
    if not isinstance(arguments, dict) or not set(schemas[call["name"]]) <= set(arguments):
        return "missing arguments"
    return "usable"


def call_prompts(tokens: list[int]) -> list[int]:
    """Where each assistant turn that calls a tool begins, just after its header."""
    starts = [i for i, token in enumerate(tokens) if token == HEADER_START]
    cuts = []
    for start, end in zip(starts, [*starts[1:], len(tokens)], strict=True):
        body = tokens.index(HEADER_END, start) + 2
        if CALL_START in tokens[body:end] and tokens[end - 1] in (TURN_END, MESSAGE_END):
            cuts.append(body)
    return cuts


def select_prompts(rows: list[dict], tokenizer) -> list[dict]:
    """``PROMPTS`` prompts, taken one per conversation in turn so that long ones do not dominate."""
    rng, queues = np.random.default_rng(0), []
    for row in rows:
        tokens = row["input_ids"]
        starts = [i for i, token in enumerate(tokens) if token == HEADER_START]
        schemas = tool_schemas(tokenizer.decode(tokens[: starts[1]])) if len(starts) > 1 else {}
        # The first turn is the system turn, whose instructions show the call format.
        cuts = [cut for cut in call_prompts(tokens) if cut > starts[1]] if schemas else []
        if cuts:
            order = rng.permutation(len(cuts))
            queues.append(
                [{"category": row["category"], "tokens": tokens[: cuts[i]], "schemas": schemas} for i in order]
            )
    prompts = []
    while queues and len(prompts) < PROMPTS:
        prompts += [queue.pop(0) for queue in queues]
        queues = [queue for queue in queues if queue]
    return prompts[:PROMPTS]


def ask(server: Server, index: int, prompt: dict) -> dict:
    choice = server.complete(
        prompt["tokens"],
        max_tokens=REPLY_TOKENS,
        temperature=1.0,
        seed=index,
        ignore_eos=False,
        stop_token_ids=[TURN_END, MESSAGE_END],
        skip_special_tokens=False,
    )["choices"][0]
    return {
        "category": prompt["category"],
        "outcome": grade(choice["text"], prompt["schemas"]),
        "finish": choice["finish_reason"],
    }


def main() -> None:
    configure_logging(level=logging.INFO)
    parser = argparse.ArgumentParser()
    for name in ("--model", "--held-out", "--output"):
        parser.add_argument(name, required=True)
    parser.add_argument("--silence-layers", type=int, nargs="*", default=[])
    args = parser.parse_args()
    configure_coreweave_s3()
    with StoragePath(args.held_out).open("rb") as stream:
        rows = pq.read_table(stream, columns=["category", "input_ids"]).to_pylist()
    prompts = select_prompts(rows, load_tokenizer(*TOKENIZER))
    with checkpoint_server(args.model, 16_640 + REPLY_TOKENS, args.silence_layers) as server:
        if server is None:
            return
        with concurrent.futures.ThreadPoolExecutor(8 * GEOMETRY.data_parallel_size) as pool:
            replies = list(pool.map(lambda item: ask(server, *item), enumerate(prompts)))
    StoragePath(args.output).write_text(json.dumps(replies))
    result(f"TOOL CALLS DONE {len(replies)}", dict(Counter(reply["outcome"] for reply in replies)))


if __name__ == "__main__":
    main()
