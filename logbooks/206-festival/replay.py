# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay the private Festival archive using only the solver-facing HTTP payload."""

import argparse
import asyncio
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import httpx
import pyarrow.parquet as pq
from openai import AsyncOpenAI
from rolloutengine.chat import ChatModel
from rolloutengine.models import ModelRequest, TraceMode
from taskcompendium.grading_result import Outcome
from taskcompendium.models import TaskSpec

from experiments.post_training.festival.corpus import Goal, Split, Workflow, engine, rollout
from experiments.post_training.festival.language import generations
from experiments.post_training.festival.measure import ARCHIVE_SHA256
from experiments.post_training.festival.reference import Coverage
from experiments.post_training.festival.transfer import TransferPolicy, Trial
from experiments.post_training.festival.validate import Control, Policy


def decode(text: str, tools: list[dict], vocabulary: dict[str, str]) -> Policy | TransferPolicy:
    """Parse a public request with the teacher clause glossary and named operations."""
    goals = {}
    app = None
    for item in tools:
        assert item.keys() == {"type", "function"} and item["type"] == "function"
        definition = item["function"]
        assert definition.keys() == {"name", "parameters"}
        name = definition["name"]
        assert name not in goals and name not in {"shell", "snapshot", "read_file", "evaluate", "execute"}
        if name.startswith("inspect_"):
            app = name.removeprefix("inspect_")
        assert app
        goals[name] = Goal(app, name)
    if text in vocabulary:
        key = vocabulary[text]
        assert f"inspect_{key.split('.')[0]}" in goals
        return TransferPolicy(key, Trial.REFERENCE)
    keys = []
    while text:
        (phrase,) = [part for part in vocabulary if text == part or text.startswith(part + " ")]
        keys.append(vocabulary[phrase])
        text = text[len(phrase) :].lstrip()
    scope, update, rule, first, second = keys
    assert scope == "scope"
    coverage = Coverage.CASCADE if rule == f"after_{first}" else Coverage(rule)
    return Policy(Workflow(goals[update], (goals[first], goals[second]), coverage), Control.REFERENCE)


class Endpoint:
    """An in-memory OpenAI endpoint with no reference to the task or grader."""

    def __init__(self, vocabulary: dict[str, str]):
        self.vocabulary = vocabulary
        self.turns = 0
        self.episodes = 0
        self.previous: list[dict] = []
        self.tools: list[dict] = []
        self.policy: Policy | TransferPolicy | None = None

    async def serve(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body.keys() == {"model", "temperature", "stream", "max_tokens", "messages", "tools"}
        assert body["stream"] is False and body["model"] == "cpu-replay" and body["temperature"] == 0
        for field in (
            b"initial_state",
            b"structured_exact",
            b"festival-v3.",
            b"workspaces/v1",
            b"grader",
            b"expected_state",
            b"provider_requirement",
            b"importer_revision",
            b"workflow_id",
            b"source_app",
        ):
            assert field not in request.content
        messages = body["messages"]
        user = messages[0]
        assert user.keys() == {"role", "content"} and user["role"] == "user"
        if len(messages) == 1:
            self.episodes += 1
            self.tools = body["tools"]
            self.policy = decode(user["content"], self.tools, self.vocabulary)
        else:
            assert body["tools"] == self.tools
            assert messages[: len(self.previous)] == self.previous
            outputs = messages[len(self.previous) :]
            for output, call in zip(outputs, self.previous[-1]["tool_calls"], strict=True):
                assert output["role"] == "tool" and output.keys() <= {"role", "tool_call_id", "content", "name"}
                assert output["tool_call_id"] == call["id"]
                assert "error" not in json.loads(output["content"])
        assert self.policy
        turn = await self.policy(ModelRequest(messages=tuple(messages), options={"tools": self.tools}))
        self.previous = [*messages, turn.message]
        self.turns += 1
        finish = "tool_calls" if "tool_calls" in turn.message else "stop"
        return httpx.Response(
            200,
            json={
                "id": "cpu",
                "created": 0,
                "model": "cpu-replay",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": turn.message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
        )


async def replay(rows: tuple[str, ...], vocabulary: dict[str, str]) -> int:
    endpoint = Endpoint(vocabulary)
    runtime = engine()
    transport = httpx.MockTransport(endpoint.serve)
    async with AsyncOpenAI(
        api_key="EMPTY",
        base_url="http://replay.test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=transport),
    ) as client:
        model = ChatModel(client, "cpu-replay", max_tokens=8192, extra_body={"temperature": 0})
        for raw in rows:
            task = TaskSpec.model_validate_json(raw)
            result = await runtime.run_task(rollout(task, TraceMode.MESSAGES), model)
            assert result.grade.status == Outcome.GRADED and result.grade.reward == 1.0, task.id
            assert endpoint.previous[0]["content"] == task.context.events[0].content
            assert endpoint.tools == [
                {"type": "function", "function": t.model_dump(exclude_none=True)} for t in task.interaction_tools
            ]
    assert len(rows) == endpoint.episodes
    return endpoint.turns


def worker(rows: tuple[str, ...], vocabulary: dict[str, str]) -> int:
    return asyncio.run(replay(rows, vocabulary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    if not __debug__ or sha256(args.archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Use the pinned archive with Python assertions enabled")
    with TemporaryDirectory() as directory, ZipFile(args.archive) as archive:
        archive.extractall(directory)
        root = Path(directory) / "v3"
        phrases = generations(root / "teacher.jsonl")
        vocabulary = {row.text: row.key for row in phrases}
        assert len(vocabulary) == len(phrases)
        with ProcessPoolExecutor(args.workers) as pool:
            for split in Split:
                rows = pq.read_table(root / "parquet" / f"{split}.parquet")["task_spec"].to_pylist()
                turns = sum(pool.map(partial(worker, vocabulary=vocabulary), batched(rows, 40)))
                print(split, len(rows), turns, flush=True)


if __name__ == "__main__":
    main()
