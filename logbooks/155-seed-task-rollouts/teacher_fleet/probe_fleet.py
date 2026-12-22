# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Probe teacher endpoints from inside their cluster and print one health line each.

Run it as a cheap in-region CPU job on the cluster that hosts the teachers; the endpoint registry is only
reachable from inside Iris, and a registered pod address is only routable inside that cluster::

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --cpu 1 --memory 4g --disk 5g \
        --secret-behavior isolate -- python probe_fleet.py /serve/teacher-deepseek /serve/teacher-ergo
"""

import argparse
import json
import sys

import requests
from iris.client.client import iris_ctx

MODELS_TIMEOUT_SECONDS = 20
METRICS_TIMEOUT_SECONDS = 20
_SERVED_COUNT = "vllm:num_requests_running"
_WAITING_COUNT = "vllm:num_requests_waiting"
_GENERATION_TOKENS = "vllm:generation_tokens_total"


def _sample_counters(text: str) -> dict[str, float]:
    """Sum the named Prometheus counters across labels."""
    totals: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, rest = line.partition("{")
        if rest:
            _, _, value = rest.partition("}")
        else:
            name, _, value = line.partition(" ")
        metric = name.strip()
        if metric not in (_SERVED_COUNT, _WAITING_COUNT, _GENERATION_TOKENS):
            continue
        try:
            totals[metric] = totals.get(metric, 0.0) + float(value.strip().split()[0])
        except (ValueError, IndexError):
            continue
    return totals


def _probe(endpoint: str) -> str:
    instances = iris_ctx().client.list_endpoint_instances(endpoint)
    if not instances:
        return f"{endpoint:28s} not-registered"
    address = instances[0].address.rstrip("/")
    metadata = dict(instances[0].metadata)
    try:
        models = requests.get(f"{address}/v1/models", timeout=MODELS_TIMEOUT_SECONDS).json()
    except Exception as exc:  # noqa: BLE001 - a probe reports every failure mode instead of raising
        # Never render the exception text: a redirect chain can carry an endpoint capability token, which
        # is a credential, and that text would land in the job log.
        return f"{endpoint:28s} address={address} request-failed {type(exc).__name__}"
    served = [entry.get("id") for entry in models.get("data", [])]
    counters: dict[str, float] = {}
    try:
        counters = _sample_counters(requests.get(f"{address}/metrics", timeout=METRICS_TIMEOUT_SECONDS).text)
    except Exception:  # noqa: BLE001 - metrics are diagnostic, not the health signal
        counters = {}
    parts = [f"{endpoint:28s} ok served={served}"]
    for key in (_SERVED_COUNT, _WAITING_COUNT, _GENERATION_TOKENS):
        if key in counters:
            parts.append(f"{key.split(':')[-1]}={counters[key]:g}")
    for key in ("max_model_len", "tensor_parallel_size", "data_parallel_size", "pipeline_parallel_size", "task_count"):
        if key in metadata:
            parts.append(f"{key}={metadata[key]}")
    return " ".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoints", nargs="+", help="absolute endpoint names to probe")
    parser.add_argument("--json", action="store_true", help="print one JSON object per endpoint")
    args = parser.parse_args()
    for endpoint in args.endpoints:
        line = _probe(endpoint)
        if args.json:
            print(json.dumps({"line": line}))
        else:
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
