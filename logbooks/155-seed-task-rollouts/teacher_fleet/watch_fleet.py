# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Wait for teacher endpoints on this cluster to answer, then print a readiness and health report.

Run it as a small in-region CPU job on the cluster that hosts the endpoints, so the endpoint registry and
the pod addresses are local::

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --cpu 2 --memory 8g --disk 5g \\
        --enable-extra-resources --secret-behavior isolate -- \\
        python -c "$(cat watch_fleet.py)" --timeout-minutes 90 /serve/teacher-deepseek ...

The job exits 0 when it finishes waiting, whatever the outcome, so ``iris job wait`` returns the report.
"""

import argparse
import sys
import time

import requests
from iris.client.client import iris_ctx

POLL_SECONDS = 20
MODELS_TIMEOUT_SECONDS = 20
METRICS_TIMEOUT_SECONDS = 20
_PROBE_METRICS = ("vllm:num_requests_running", "vllm:generation_tokens_total")


def _sum_counters(text: str) -> dict[str, float]:
    totals: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, rest = line.partition("{")
        value = rest.rpartition("}")[2] if rest else line.partition(" ")[2]
        metric = name.strip()
        if metric not in _PROBE_METRICS:
            continue
        try:
            totals[metric] = totals.get(metric, 0.0) + float(value.strip().split()[0])
        except (ValueError, IndexError):
            continue
    return totals


def _ready_state(endpoint: str) -> tuple[str, dict[str, str], list[str]] | None:
    """Return (address, metadata, served model ids) once the endpoint answers, else None."""
    instances = iris_ctx().client.list_endpoint_instances(endpoint)
    if not instances:
        return None
    address = instances[0].address.rstrip("/")
    try:
        payload = requests.get(f"{address}/v1/models", timeout=MODELS_TIMEOUT_SECONDS).json()
    except Exception:  # noqa: BLE001 - not answering yet is the normal case while booting
        return None
    served = [entry.get("id") for entry in payload.get("data", [])]
    return address, dict(instances[0].metadata), served


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-minutes", type=float, default=90.0)
    parser.add_argument("endpoints", nargs="+")
    args = parser.parse_args()

    deadline = time.monotonic() + args.timeout_minutes * 60
    started = time.monotonic()
    pending = list(args.endpoints)
    ready: dict[str, tuple[float, str, dict[str, str], list[str]]] = {}
    while pending and time.monotonic() < deadline:
        for endpoint in list(pending):
            state = _ready_state(endpoint)
            if state is None:
                continue
            address, metadata, served = state
            ready[endpoint] = (time.monotonic() - started, address, metadata, served)
            pending.remove(endpoint)
            print(f"READY {endpoint} after {ready[endpoint][0]:.0f}s served={served} address={address}")
        if pending:
            time.sleep(POLL_SECONDS)

    for endpoint in args.endpoints:
        if endpoint not in ready:
            print(f"TIMEOUT {endpoint} not answering after {args.timeout_minutes:.0f} minutes")
            continue
        elapsed, address, metadata, served = ready[endpoint]
        parts = [f"HEALTH {endpoint}", f"ready_after={elapsed:.0f}s", f"served={served}"]
        for key in ("max_model_len", "tensor_parallel_size", "data_parallel_size", "pipeline_parallel_size", "task_count"):
            if key in metadata:
                parts.append(f"{key}={metadata[key]}")
        try:
            counters = _sum_counters(requests.get(f"{address}/metrics", timeout=METRICS_TIMEOUT_SECONDS).text)
            for key, value in sorted(counters.items()):
                parts.append(f"{key.split(':')[-1]}={value:g}")
        except Exception as exc:  # noqa: BLE001 - metrics are diagnostic only
            parts.append(f"metrics_unavailable={type(exc).__name__}")
        print(" ".join(parts))
    print(f"SUMMARY ready={len(ready)}/{len(args.endpoints)} waited={time.monotonic() - started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
