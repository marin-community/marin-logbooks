# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check teacher endpoints from inside their cluster, and report free nodes.

Run it as a small in-region CPU job: the endpoint registry is only reachable from inside Iris, and a
registered pod address is only routable inside its own cluster::

    uv run iris --cluster=marin job run --target-cluster cw-us-west-01a --cpu 1 --memory 4g --disk 5g \\
        --secret-behavior isolate -- python cutover_probe.py probe /serve/teacher-hy4 \\
        --task-prefix /benfeuer/teacher-hy4-n2

``probe`` sends one text request and one image+text request (a generated chart PNG) to the selected
instance of every endpoint and prints one JSON line per request with status, answer and latency.
``--task-prefix`` selects the instance registered by a named root, which is what a rolling restart needs:
while the old and the new root both serve one endpoint name, the prefix says which one to probe.

``capacity`` prints the node census the replacement has to fit into: every worker, whether it carries a
running job, and its GPU count.
"""

import argparse
import base64
import io
import json
import time

import requests
from iris.client.client import iris_ctx
from PIL import Image, ImageDraw

MODELS_TIMEOUT_SECONDS = 20
CHAT_TIMEOUT_SECONDS = 300
POLL_SECONDS = 20
# Reasoning teachers answer after thinking, so a small budget would report an empty content field.
MAX_TOKENS = 512
CHART_VALUES = (12, 47, 33, 58, 21)
CHART_LABELS = ("A", "B", "C", "D", "E")
ANSWER_EXCERPT_CHARS = 240


def _chart_data_uri() -> str:
    """Render a labelled bar chart as a PNG data URI, so the request carries a real image."""
    width, height, margin = 640, 400, 60
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.line((margin, height - margin, width - 20, height - margin), fill=(0, 0, 0), width=2)
    draw.line((margin, 20, margin, height - margin), fill=(0, 0, 0), width=2)
    draw.text((margin, 20), "Weekly throughput by shard", fill=(0, 0, 0))
    tallest = max(CHART_VALUES)
    plot_height = height - 2 * margin
    slot = (width - 2 * margin) / len(CHART_VALUES)
    for index, (label, value) in enumerate(zip(CHART_LABELS, CHART_VALUES, strict=True)):
        left = margin + slot * index + slot * 0.2
        right = margin + slot * (index + 1) - slot * 0.2
        top = height - margin - plot_height * value / tallest
        draw.rectangle((left, top, right, height - margin), fill=(24, 140, 80))
        draw.text((left, top - 14), str(value), fill=(0, 0, 0))
        draw.text((left, height - margin + 6), label, fill=(0, 0, 0))
    payload = io.BytesIO()
    canvas.save(payload, format="PNG")
    return "data:image/png;base64," + base64.b64encode(payload.getvalue()).decode("ascii")


def _select_instance(endpoint: str, task_prefix: str | None):
    """Return the endpoint instance served by ``task_prefix`` or the first live one."""
    instances = iris_ctx().client.list_endpoint_instances(endpoint)
    if task_prefix is None:
        return instances[0] if instances else None, len(instances)
    matching = [instance for instance in instances if instance.task_id.startswith(task_prefix)]
    return (matching[0] if matching else None), len(instances)


def _wait_for_instance(endpoint: str, task_prefix: str | None, wait_minutes: float):
    """Poll until the selected instance answers ``/v1/models``, or the wait runs out."""
    deadline = time.monotonic() + wait_minutes * 60
    while True:
        instance, registered = _select_instance(endpoint, task_prefix)
        if instance is not None and _models(instance.address) is not None:
            return instance, registered
        if time.monotonic() >= deadline:
            return instance, registered
        time.sleep(POLL_SECONDS)


def _models(address: str) -> dict | None:
    """Fetch the model list from one serving address, or None while it is not answering."""
    if not address.startswith(("http://", "https://")):
        address = f"http://{address}"
    try:
        return requests.get(f"{address.rstrip('/')}/v1/models", timeout=MODELS_TIMEOUT_SECONDS).json()
    except Exception:  # noqa: BLE001 - not answering yet is the normal case while booting
        return None


def _post_chat(address: str, model: str, messages: list[dict]) -> dict:
    started = time.monotonic()
    try:
        response = requests.post(
            f"{address}/v1/chat/completions",
            json={"model": model, "messages": messages, "max_tokens": MAX_TOKENS, "temperature": 0},
            timeout=CHAT_TIMEOUT_SECONDS,
        )
    except Exception as exc:  # noqa: BLE001 - a probe reports every failure mode as a result line
        return {"status": None, "error": type(exc).__name__, "latency_ms": round((time.monotonic() - started) * 1000)}
    latency_ms = round((time.monotonic() - started) * 1000)
    if not response.ok:
        return {"status": response.status_code, "error": _error_class(response), "latency_ms": latency_ms}
    payload = response.json()
    choices = payload.get("choices") or [{}]
    message = choices[0].get("message") or {}
    answer = str(message.get("content") or "")
    if not answer:
        # Reasoning teachers spend a small budget on thinking first; record what they did emit.
        answer = "[reasoning only] " + str(message.get("reasoning_content") or "")
    return {
        "status": response.status_code,
        "latency_ms": latency_ms,
        "answer": answer[:ANSWER_EXCERPT_CHARS],
        "finish_reason": choices[0].get("finish_reason"),
        "prompt_tokens": (payload.get("usage") or {}).get("prompt_tokens"),
        "completion_tokens": (payload.get("usage") or {}).get("completion_tokens"),
    }


def _error_class(response: requests.Response) -> str:
    """Summarize a failed response without echoing URLs, which can carry capability tokens."""
    try:
        message = str((response.json().get("error") or {}).get("message", ""))
    except ValueError:
        message = response.text
    for word in message.split():
        if "://" in word:
            message = message.replace(word, "<url>")
    return message[:ANSWER_EXCERPT_CHARS] or f"http {response.status_code}"


def _probe_instance(endpoint: str, instance, registered: int, task_prefix: str | None) -> list[dict]:
    """Run the three checks against one registered instance of ``endpoint``."""
    header = {
        "endpoint": endpoint,
        "task_prefix": task_prefix,
        "registered_instances": registered,
        "task_id": instance.task_id,
    }
    address = instance.address.rstrip("/")
    if not address.startswith(("http://", "https://")):
        address = f"http://{address}"
    header["address"] = address
    models = _models(address)
    if models is None:
        return [{**header, "kind": "models", "status": None, "error": "not answering"}]
    model = models["data"][0]["id"]
    text = _post_chat(
        address,
        model,
        [{"role": "user", "content": "Reply with the single word OK."}],
    )
    image = _post_chat(
        address,
        model,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Reply with only the number printed above the tallest bar."},
                    {"type": "image_url", "image_url": {"url": _chart_data_uri()}},
                ],
            }
        ],
    )
    return [
        {**header, "kind": "models", "status": 200, "model": model},
        {**header, "kind": "text", **text},
        {**header, "kind": "image", **image},
    ]


def _probe(endpoint: str, task_prefix: str | None, wait_minutes: float, all_instances: bool) -> list[dict]:
    wait_started = time.monotonic()
    instance, registered = _wait_for_instance(endpoint, task_prefix, wait_minutes)
    waited_s = round(time.monotonic() - wait_started)
    header = {
        "endpoint": endpoint,
        "task_prefix": task_prefix,
        "registered_instances": registered,
        "waited_s": waited_s,
    }
    if instance is None:
        return [{**header, "kind": "select", "status": None, "error": "no matching instance"}]
    instances = iris_ctx().client.list_endpoint_instances(endpoint) if all_instances else [instance]
    lines: list[dict] = []
    for each in instances:
        lines.extend(_probe_instance(endpoint, each, registered, task_prefix))
    return lines


def _capacity() -> dict:
    """Summarize worker occupancy and GPUs on this cluster."""
    workers = iris_ctx().client.list_workers()
    healthy = [worker for worker in workers if worker.healthy]
    idle = [worker for worker in healthy if not worker.running_job_ids]
    gpu = [worker for worker in healthy if worker.metadata.gpu_count]
    return {
        "workers": len(workers),
        "healthy": len(healthy),
        "gpu_workers": len(gpu),
        "idle_workers": len(idle),
        "idle_gpu_workers": len([worker for worker in gpu if not worker.running_job_ids]),
        "idle_gpu_nodes": sum(1 for worker in gpu if not worker.running_job_ids),
        "gpus_per_worker": sorted({worker.metadata.gpu_count for worker in gpu}),
        "scale_groups": sorted({worker.scale_group for worker in healthy if worker.scale_group}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "capacity"))
    parser.add_argument("endpoints", nargs="*", help="absolute endpoint names to probe")
    parser.add_argument("--task-prefix", default=None, help="task-id prefix selecting one root's instance")
    parser.add_argument(
        "--wait-minutes", type=float, default=0.0, help="poll for the selected instance before probing"
    )
    parser.add_argument(
        "--all-instances",
        action="store_true",
        help="probe every registration of the name, not just one, so a name served by several roots is fully"
        " covered",
    )
    args = parser.parse_args()

    if args.mode == "capacity":
        print(json.dumps(_capacity(), sort_keys=True))
        return 0
    if not args.endpoints:
        parser.error("probe needs at least one endpoint")
    failed = 0
    for endpoint in args.endpoints:
        for line in _probe(endpoint, args.task_prefix, args.wait_minutes, args.all_instances):
            print(json.dumps(line, sort_keys=True), flush=True)
            if line.get("status") != 200:
                failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
