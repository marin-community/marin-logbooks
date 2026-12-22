# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sample teacher-endpoint throughput over a fixed window and print a per-endpoint report.

Run it in-region so the pod addresses are routable. It reads the vLLM counters twice, ``--seconds``
apart, and reports aggregate generation tokens per second, prompt tokens per second, the request
concurrency it observed, and the KV-cache occupancy::

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --cpu 2 --memory 8g --disk 5g \\
        --enable-extra-resources --secret-behavior isolate -- \\
        python -c "$(cat sample_throughput.py)" --seconds 120 /serve/teacher-ergo

Only pod addresses and counters are printed; capability URLs and other credential-bearing text never are.
"""

import argparse
import sys
import time

import requests
from iris.client.client import iris_ctx

METRICS_TIMEOUT_SECONDS = 20
_GENERATION = "vllm:generation_tokens_total"
_PROMPT = "vllm:prompt_tokens_total"
_RUNNING = "vllm:num_requests_running"
_WAITING = "vllm:num_requests_waiting"
_KV = "vllm:kv_cache_usage_perc"
_SUCCESS = "vllm:request_success_total"


def _read(address: str) -> dict[str, float]:
    text = requests.get(f"{address}/metrics", timeout=METRICS_TIMEOUT_SECONDS).text
    totals: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, rest = line.partition("{")
        value = rest.rpartition("}")[2] if rest else line.partition(" ")[2]
        metric = name.strip()
        if metric not in (_GENERATION, _PROMPT, _RUNNING, _WAITING, _KV, _SUCCESS):
            continue
        try:
            totals[metric] = totals.get(metric, 0.0) + float(value.strip().split()[0])
        except (ValueError, IndexError):
            continue
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=120.0, help="measurement window")
    parser.add_argument("--nodes", action="append", default=[], help="endpoint=NODES_PER_REPLICA, repeatable")
    parser.add_argument("endpoints", nargs="+")
    args = parser.parse_args()
    nodes = {item.partition("=")[0]: int(item.partition("=")[2]) for item in args.nodes if "=" in item}

    addresses: dict[str, str] = {}
    for endpoint in args.endpoints:
        instances = iris_ctx().client.list_endpoint_instances(endpoint)
        if not instances:
            print(f"MISSING {endpoint} not registered")
            continue
        addresses[endpoint] = instances[0].address.rstrip("/")
    first = {endpoint: _read(address) for endpoint, address in addresses.items()}
    started = time.monotonic()
    time.sleep(args.seconds)
    observed = time.monotonic() - started
    for endpoint, address in addresses.items():
        before, after = first[endpoint], _read(address)
        generated = after.get(_GENERATION, 0.0) - before.get(_GENERATION, 0.0)
        prompted = after.get(_PROMPT, 0.0) - before.get(_PROMPT, 0.0)
        succeeded = after.get(_SUCCESS, 0.0) - before.get(_SUCCESS, 0.0)
        per_node = ""
        if endpoint in nodes and nodes[endpoint] > 0:
            per_node = f" tok_s_per_node={generated / observed / nodes[endpoint]:.0f}"
        print(
            f"THROUGHPUT {endpoint} window_s={observed:.0f} output_tok_s={generated / observed:.0f}"
            f"{per_node} prompt_tok_s={prompted / observed:.0f} requests_done={succeeded:.0f}"
            f" running={after.get(_RUNNING, 0):.0f} waiting={after.get(_WAITING, 0):.0f}"
            f" kv_cache={after.get(_KV, 0.0):.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
