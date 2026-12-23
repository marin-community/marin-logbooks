# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure fixed-load serving throughput on teacher endpoints, in-region.

Sends a fixed number of concurrent chat completions with a fixed prompt and output budget to each endpoint and
reports completion tokens per second, aggregate and per node. This is the serving ceiling at a known
concurrency, which is what replica sizing needs; it is not the rollout mix (which the rollout-driver's
calibration measures), and the two should be reported separately.

Run it in-region so the pod addresses are routable::

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --cpu 4 --memory 16g --disk 5g \\
        --enable-extra-resources --secret-behavior isolate -- \\
        python -c "$(cat bench_endpoint.py)" --concurrency 16 --max-tokens 512 --rounds 2 \\
        --nodes /serve/teacher-ergo=2 /serve/teacher-ergo

Prints addresses and counters only; never a capability URL or other credential-bearing text.
"""

import argparse
import concurrent.futures
import json
import sys
import time

import requests
from iris.client.client import iris_ctx

REQUEST_TIMEOUT_SECONDS = 900
FILLER = (
    "You are reviewing a long technical document. Read the passage and answer the question precisely. "
    "The passage discusses distributed systems, storage tiers, and scheduling policies in detail. "
)
QUESTION = "\n\nQuestion: summarise the scheduling policy in one sentence, then list its three invariants.\n"


def _prompt(target_words: int) -> str:
    """Repeat filler until the prompt reaches roughly ``target_words`` words."""
    repeats = max(1, target_words // len(FILLER.split()))
    return FILLER * repeats + QUESTION


def _one_request(base_url: str, model: str, prompt: str, max_tokens: int) -> tuple[int, float]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    started = time.monotonic()
    response = requests.post(
        f"{base_url}/chat/completions",
        data=json.dumps(payload),
        headers={"Content-Type": "application/json", "Authorization": "Bearer unused"},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    body = response.json()
    return int(body["usage"]["completion_tokens"]), time.monotonic() - started


def _round(base_url: str, model: str, prompt: str, max_tokens: int, concurrency: int) -> tuple[int, float]:
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_one_request, base_url, model, prompt, max_tokens) for _ in range(concurrency)]
        results = [future.result() for future in futures]
    elapsed = time.monotonic() - started
    return sum(tokens for tokens, _ in results), elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--prompt-words", type=int, default=600)
    parser.add_argument("--rounds", type=int, default=2, help="timed rounds; one warm-up round always precedes")
    parser.add_argument("--nodes", action="append", default=[], help="endpoint=NODES_PER_REPLICA, repeatable")
    parser.add_argument("endpoints", nargs="+")
    args = parser.parse_args()
    nodes = {item.partition("=")[0]: int(item.partition("=")[2]) for item in args.nodes if "=" in item}
    prompt = _prompt(args.prompt_words)

    for endpoint in args.endpoints:
        instances = iris_ctx().client.list_endpoint_instances(endpoint)
        if not instances:
            print(f"BENCH {endpoint} not-registered")
            continue
        base_url = instances[0].address.rstrip("/") + "/v1"
        metadata = dict(instances[0].metadata)
        model = metadata.get("model", "")
        try:
            models = requests.get(f"{base_url}/models", timeout=60).json()
            served = [entry.get("id") for entry in models.get("data", [])]
            model = served[0] if served else model
        except Exception:  # noqa: BLE001 - fall back to the registered name
            pass
        try:
            _round(base_url, model, prompt, args.max_tokens, args.concurrency)  # warm-up, untimed
            best = 0.0
            tokens_total = 0
            elapsed_total = 0.0
            for _ in range(args.rounds):
                tokens, elapsed = _round(base_url, model, prompt, args.max_tokens, args.concurrency)
                tokens_total += tokens
                elapsed_total += elapsed
                best = max(best, tokens / elapsed)
            per_node = best / nodes[endpoint] if endpoint in nodes and nodes[endpoint] else None
            suffix = f" tok_s_per_node={per_node:.0f}" if per_node else ""
            print(
                f"BENCH {endpoint} concurrency={args.concurrency} max_tokens={args.max_tokens} "
                f"output_tok_s_best={best:.0f}{suffix} "
                f"mean_per_request_tok={tokens_total / (args.concurrency * args.rounds):.0f} "
                f"wall_per_round_s={elapsed_total / args.rounds:.1f}"
            )
        except Exception as error:  # noqa: BLE001 - verdict only, message may quote request context
            print(f"BENCH {endpoint} failed kind={type(error).__name__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
