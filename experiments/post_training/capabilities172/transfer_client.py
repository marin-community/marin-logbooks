# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Receipt-bound, resumable first-answer evaluations for an existing server."""

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import aiohttp
from finestore.rl.run_records import LaunchReceipt

from vendor.skyrl.marinskyrl.checkpoint_paths import GLOBAL_STEP_PREFIX, policy_export_path
from vendor.skyrl.marinskyrl.resource_locator import join_resource_path

BASE_MODEL = "open-athena/Marin-Snowball-67B-A2B-v0.1"
BASE_REVISION = "adc0078a19a4383bc998fcdb43867b3360baf5f3"
Transport = Callable[[str, dict[str, Any] | None], Awaitable[dict[str, Any]]]


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Task:
    """An independent test case, with its exact OpenAI-format conversation."""

    id: str
    messages: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class SampledTask:
    """A separately seeded sample of an independent conversation."""

    id: str
    messages: tuple[dict[str, str], ...]
    seed: int
    temperature: float


@dataclass(frozen=True)
class Budget:
    """Completion limit and limits checked against the server's token usage."""

    max_completion_tokens: int
    max_prompt_tokens: int
    max_request_tokens: int

    def __post_init__(self) -> None:
        if min(self.max_completion_tokens, self.max_prompt_tokens, self.max_request_tokens) <= 0:
            raise ValueError("Token budgets must be positive")
        if self.max_completion_tokens > self.max_request_tokens:
            raise ValueError("Completion budget exceeds request budget")


@dataclass(frozen=True)
class Binding:
    """Identity from a successful terminal receipt or the pinned released base."""

    api_model: str
    revision: str | None
    global_step: int | None
    receipt_sha256: str | None
    tokenizer_uri: str | None
    tokenizer_revision: str | None

    @classmethod
    def exported(cls, receipt: dict[str, Any]) -> "Binding":
        """Bind the API model ID to the exact exported policy in a successful receipt."""
        result = receipt.get("result")
        if not isinstance(result, dict) or result.get("state") != "succeeded":
            raise ValueError("A successful terminal receipt is required")
        model = result.get("model")
        if model is None and receipt.get("config", {}).get("run", {}).get("mode") == "checkpoint_export":
            return cls._converted(receipt)
        if not isinstance(model, dict):
            raise ValueError("Receipt has no exported policy")
        uri, step = model.get("policy_export_uri"), model.get("global_step")
        if (
            not isinstance(uri, str)
            or not uri.startswith(("s3://", "gs://"))
            or not isinstance(step, int)
            or isinstance(step, bool)
            or step < 0
        ):
            raise ValueError("Invalid exported policy URI or step")
        return cls(uri, None, step, _digest(receipt), model.get("tokenizer_uri"), model.get("tokenizer_revision"))

    @classmethod
    def _converted(cls, receipt: dict[str, Any]) -> "Binding":
        """Read the conversion job's own receipt for a retained training checkpoint."""
        launch = LaunchReceipt.model_validate(receipt)
        config, result = launch.config, launch.result
        try:
            run = config["run"]
            export = config["skyrl"]["checkpoint_export"]
            step = export["step"]
            artifacts = config["artifacts"]
            root = artifacts["export_root"]
            model = config["inputs"]["model"]
            if (
                run["mode"] != "checkpoint_export"
                or result.iris_job_state != "succeeded"
                or result.iris_exit_code != 0
                or not result.iris_job_id
                or result.run_id != run["id"]
                or result.attempt_id != run["attempt_id"]
                or not isinstance(step, int)
                or isinstance(step, bool)
                or step <= 0
                or not isinstance(root, str)
                or not root.startswith(("s3://", "gs://"))
                or export["export_root"] != root
                or export["checkpoint_path"]
                != join_resource_path(artifacts["checkpoint_root"], f"{GLOBAL_STEP_PREFIX}{step}")
            ):
                raise ValueError("Inconsistent checkpoint export receipt")
            return cls(
                policy_export_path(root, step),
                None,
                step,
                _digest(receipt),
                model["tokenizer_uri"],
                model["tokenizer_revision"],
            )
        except KeyError as error:
            raise ValueError(f"Missing checkpoint export field {error}") from error

    @classmethod
    def released_base(cls) -> "Binding":
        """Bind to the specified published Snowball revision."""
        return cls(BASE_MODEL, BASE_REVISION, None, None, BASE_MODEL, BASE_REVISION)


def _request(task: Task | SampledTask, binding: Binding, budget: Budget) -> dict[str, Any]:
    request: dict[str, Any] = {
        "model": binding.api_model,
        "messages": task.messages,
        "temperature": 0,
        "top_p": 1.0,
        "max_tokens": budget.max_completion_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if isinstance(task, SampledTask):
        request["temperature"] = task.temperature
        request["seed"] = task.seed
    return request


def _panel_identity(tasks: Sequence[Task | SampledTask], binding: Binding, budget: Budget, endpoint: str) -> str:
    if (
        not tasks
        or len({task.id for task in tasks}) != len(tasks)
        or any(not task.id or not task.messages for task in tasks)
    ):
        raise ValueError("Panel must have unique, nonempty task IDs and messages")
    if not endpoint:
        raise ValueError("Endpoint identity is required")
    return _digest(
        {"endpoint": endpoint, "binding": asdict(binding), "budget": asdict(budget), "tasks": [asdict(t) for t in tasks]}
    )


@dataclass(frozen=True)
class CompletedPrefix:
    """A frozen prefix from a previous endpoint serving the same model."""

    endpoint: str
    through_bytes: int
    sha256: str


def _transitions(path: Path, endpoint: str) -> list[CompletedPrefix]:
    sidecar = path.with_suffix(".handover.json")
    if not sidecar.exists():
        return []
    manifest = json.loads(sidecar.read_text())
    if manifest["destination"] != endpoint or not manifest["prefixes"]:
        raise ValueError("Wrong or empty endpoint handover")
    return [CompletedPrefix(**item) for item in manifest["prefixes"]]


def _segments(path: Path, endpoint: str) -> list[tuple[str, bytes]]:
    prefixes = _transitions(path, endpoint)
    if not path.exists() and not prefixes:
        return []
    data = path.read_bytes()
    result = []
    start = 0
    for prefix in prefixes:
        end = prefix.through_bytes
        if (
            not start < end <= len(data)
            or data[end - 1 : end] != b"\n"
            or hashlib.sha256(data[:end]).hexdigest() != prefix.sha256
        ):
            raise ValueError(f"Damaged endpoint handover in {path.name}")
        result.append((prefix.endpoint, data[start:end]))
        start = end
    result.append((endpoint, data[start:]))
    return result


def handover(
    path: Path,
    tasks: Sequence[Task | SampledTask],
    binding: Binding,
    budget: Budget,
    previous: str,
    destination: str,
) -> int:
    """Seal saved replies after a stopped endpoint. Call only with no active writer."""
    if not destination or destination == previous:
        raise ValueError("A distinct destination endpoint is required")
    rows = load_rows(path, tasks, binding, budget, previous)
    if not rows:
        raise ValueError("No completed answers to transfer")
    prefixes = _transitions(path, previous)
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        raise ValueError("Cannot freeze an incomplete line")
    # A server may itself be preempted before returning any new replies.
    if not prefixes or len(data) > prefixes[-1].through_bytes:
        prefixes.append(CompletedPrefix(previous, len(data), hashlib.sha256(data).hexdigest()))
    sidecar = path.with_suffix(".handover.json")
    temp = sidecar.with_suffix(".pending")
    with temp.open("x") as out:
        json.dump({"destination": destination, "prefixes": [asdict(p) for p in prefixes]}, out, sort_keys=True)
    temp.replace(sidecar)
    return len(rows)


def load_rows(
    path: Path, tasks: Sequence[Task | SampledTask], binding: Binding, budget: Budget, endpoint: str
) -> dict[str, dict[str, Any]]:
    """Check every request and origin, including any explicitly sealed prefixes."""
    identity = _panel_identity(tasks, binding, budget, endpoint)
    expected = {task.id: _digest(_request(task, binding, budget)) for task in tasks}
    rows: dict[str, dict[str, Any]] = {}
    for origin, segment in _segments(path, endpoint):
        panel = identity if origin == endpoint else _panel_identity(tasks, binding, budget, origin)
        for line in segment.splitlines():
            row = json.loads(line)
            key = row["id"]
            if (
                key in rows
                or key not in expected
                or row["binding"] != asdict(binding)
                or row["endpoint"] != origin
                or row["panel_sha256"] != panel
                or row["request_sha256"] != expected[key]
            ):
                raise ValueError(f"Duplicate or mismatched transfer result: {key}")
            rows[key] = row
    return rows


def _visible(message: dict[str, Any]) -> tuple[str, bool, bool]:
    content = message.get("content") or ""
    if not isinstance(content, str):
        raise ValueError("Expected text content")
    has_reasoning = bool(message.get("reasoning") or message.get("reasoning_content"))
    visible = ""
    remaining = content.replace("<|start_think|>", "<think>").replace("<|end_think|>", "</think>")
    unclosed = False
    while "<think>" in remaining:
        before, _, hidden = remaining.partition("<think>")
        visible += before
        _, close, remaining = hidden.partition("</think>")
        has_reasoning = True
        if not close:
            unclosed = True
            break
    if "</think>" in remaining:
        # A backend may return a closing tag without its opening tag.
        _, _, remaining = remaining.rpartition("</think>")
        has_reasoning = True
    return visible + remaining, has_reasoning, unclosed


async def run(
    tasks: Sequence[Task | SampledTask],
    binding: Binding,
    budget: Budget,
    endpoint: str,
    output: Path,
    transport: Transport,
    *,
    workers: int = 1,
) -> dict[str, dict[str, Any]]:
    """Run pending cases against an already running server, saving only visible answers.

    Transport accepts a route and optional JSON body. The endpoint is a caller-provided
    stable server identity; the API model listing does not attest to weight bytes.
    """
    if workers < 1:
        raise ValueError("At least one worker is required")
    rows = load_rows(output, tasks, binding, budget, endpoint)
    models = await transport("/models", None)
    if binding.api_model not in {item["id"] for item in models["data"]}:
        raise ValueError("Server does not advertise the bound model ID")
    identity = _panel_identity(tasks, binding, budget, endpoint)
    pending = (task for task in tasks if task.id not in rows)
    with output.open("a", encoding="utf-8") as stream:

        async def worker() -> None:
            for task in pending:
                request = _request(task, binding, budget)
                response = await transport("/chat/completions", request)
                (choice,) = response["choices"]
                answer, has_reasoning, unclosed_think = _visible(choice["message"])
                finish = choice["finish_reason"]
                usage = response["usage"]
                prompt = usage["prompt_tokens"]
                completion = usage["completion_tokens"]
                if not all(
                    isinstance(value, int) and not isinstance(value, bool) and value >= 0
                    for value in (prompt, completion)
                ):
                    raise ValueError("Invalid token usage")
                row = {
                    "id": task.id,
                    "panel_sha256": identity,
                    "request_sha256": _digest(request),
                    "binding": asdict(binding),
                    "endpoint": endpoint,
                    "answer": answer,
                    "finish_reason": finish,
                    "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
                    "flags": {
                        "truncated": finish == "length",
                        "reasoning_present": has_reasoning,
                        "unclosed_think": unclosed_think,
                        "prompt_budget_exceeded": prompt > budget.max_prompt_tokens,
                        "completion_budget_exceeded": completion > budget.max_completion_tokens,
                        "request_budget_exceeded": prompt + completion > budget.max_request_tokens,
                    },
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                rows[task.id] = row

        if workers == 1:
            await worker()
        else:
            async with asyncio.TaskGroup() as group:
                for _ in range(min(workers, len(tasks))):
                    group.create_task(worker())
    if len(rows) != len(tasks):
        raise ValueError("Incomplete evaluation panel")
    return rows


def iris_transport(session: aiohttp.ClientSession, hub: str, endpoint: str, token: Callable[[], str]) -> Transport:
    """Construct an Iris proxy transport; callers own the session and token provider."""
    url = f"{hub.rstrip('/')}/proxy/serve.{endpoint}/v1"

    async def send(route: str, body: dict[str, Any] | None) -> dict[str, Any]:
        credential = token()
        if not credential:
            raise RuntimeError("Iris login required")
        async with session.request(
            "GET" if body is None else "POST",
            url + route,
            headers={"cf-access-token": credential},
            json=body,
            allow_redirects=False,
        ) as response:
            if response.status != 200 or "json" not in response.content_type:
                raise RuntimeError(f"Iris returned {response.status} {response.content_type}")
            return await response.json()

    return send
