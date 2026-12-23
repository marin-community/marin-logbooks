# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import transfer_client as client


def _receipt() -> dict:
    return {
        "result": {
            "state": "succeeded",
            "model": {
                "policy_export_uri": "s3://bucket/run/exports/global_step_25/policy",
                "global_step": 25,
                "tokenizer_uri": client.BASE_MODEL,
                "tokenizer_revision": client.BASE_REVISION,
            },
        }
    }


def test_resume_binds_entire_panel_receipt_endpoint_and_budgets(tmp_path):
    path = tmp_path / "results.jsonl"
    tasks = [
        client.Task("a", ({"role": "user", "content": "a"},)),
        client.Task("b", ({"role": "user", "content": "b"},)),
    ]
    binding = client.Binding.exported(_receipt())
    budget = client.Budget(12, 20, 30)

    async def broken(route, body):
        if route == "/models":
            return {"data": [{"id": binding.api_model}]}
        if body["messages"][0]["content"] == "b":
            raise RuntimeError("connection lost")
        return {
            "choices": [{"message": {"content": "<think>secret</think>42"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 5},
        }

    with pytest.raises(RuntimeError, match="connection lost"):
        asyncio.run(client.run(tasks, binding, budget, "server", path, broken))
    assert "secret" not in path.read_text()
    assert client.load_rows(path, tasks, binding, budget, "server")["a"]["answer"] == "42"

    async def complete(route, body):
        if route == "/models":
            return {"data": [{"id": binding.api_model}]}
        assert body["messages"][0]["content"] == "b"
        return {
            "choices": [{"message": {"content": "<think>unfinished"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 21, "completion_tokens": 12},
        }

    rows = asyncio.run(client.run(tasks, binding, budget, "server", path, complete))
    assert rows["b"]["answer"] == ""
    assert rows["b"]["flags"]["unclosed_think"] and rows["b"]["flags"]["truncated"]
    assert rows["b"]["flags"]["prompt_budget_exceeded"] and rows["b"]["flags"]["request_budget_exceeded"]
    assert "unfinished" not in path.read_text()
    for changed_tasks, changed_binding, changed_budget, changed_endpoint in [
        ([*tasks, client.Task("c", ({"role": "user", "content": "new"},))], binding, budget, "server"),
        ([replace(tasks[0], messages=({"role": "user", "content": "changed"},)), tasks[1]], binding, budget, "server"),
        (tasks, client.Binding.released_base(), budget, "server"),
        (tasks, binding, replace(budget, max_completion_tokens=11), "server"),
        (tasks, binding, budget, "different-server"),
    ]:
        with pytest.raises(ValueError, match="mismatched"):
            client.load_rows(path, changed_tasks, changed_binding, changed_budget, changed_endpoint)


def test_receipt_and_server_identity_must_agree(tmp_path):
    receipt = _receipt()
    receipt["result"]["state"] = "failed"
    with pytest.raises(ValueError, match="successful"):
        client.Binding.exported(receipt)
    receipt["result"]["state"] = "succeeded"
    receipt["result"]["model"] = None
    with pytest.raises(ValueError, match="no exported"):
        client.Binding.exported(receipt)

    async def wrong_model(route, body):
        return {"data": [{"id": client.BASE_MODEL}]}

    with pytest.raises(ValueError, match="advertise"):
        asyncio.run(
            client.run(
                [client.Task("a", ({"role": "user", "content": "x"},))],
                client.Binding.exported(_receipt()),
                client.Budget(10, 10, 20),
                "endpoint",
                tmp_path / "out",
                wrong_model,
            )
        )
    assert not (tmp_path / "out").exists()


def test_duplicate_rows_are_rejected(tmp_path):
    path = tmp_path / "out"
    tasks = [client.Task("a", ({"role": "user", "content": "x"},))]
    binding = client.Binding.released_base()
    budget = client.Budget(10, 10, 20)

    async def respond(route, body):
        if route == "/models":
            return {"data": [{"id": client.BASE_MODEL}]}
        return {
            "choices": [{"message": {"content": "yes", "reasoning": "hidden"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4},
        }

    asyncio.run(client.run(tasks, binding, budget, "base", path, respond))
    row = json.loads(path.read_text())
    assert row["answer"] == "yes" and row["flags"]["reasoning_present"]
    assert "hidden" not in path.read_text()
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        client.load_rows(path, tasks, binding, budget, "base")


def test_workers_save_one_visible_reply_for_each_id(tmp_path):
    tasks = [client.Task(str(i), ({"role": "user", "content": str(i)},)) for i in range(9)]
    binding = client.Binding.released_base()
    budget = client.Budget(42, 8, 50)
    path = tmp_path / "parallel.jsonl"
    requests = []

    async def send(route, body):
        if route == "/models":
            return {"data": [{"id": binding.api_model}]}
        item = body["messages"][0]["content"]
        requests.append(item)
        await asyncio.sleep(0)
        return {
            "choices": [{"message": {"content": "<|start_think|>private<|end_think|>" + item}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 5},
        }

    asyncio.run(client.run(tasks, binding, budget, "base", path, send, workers=4))
    rows = client.load_rows(path, tasks, binding, budget, "base")
    assert sorted(requests) == [str(i) for i in range(9)]
    assert {key: row["answer"] for key, row in rows.items()} == {str(i): str(i) for i in range(9)}
    assert "private" not in path.read_text()
