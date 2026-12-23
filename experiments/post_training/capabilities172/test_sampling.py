# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections import Counter
from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import sampling
from experiments.post_training.capabilities172 import transfer_client as client


def test_samples_preserve_greedy_identity_and_bind_each_draw(tmp_path):
    binding = client.Binding.released_base()
    budget = client.Budget(1024, 1024, 2048)
    messages = ({"role": "user", "content": "hello"},)
    greedy = client.Task("case", messages)
    # Fingerprints from the greedy client that wrote the archived capability panels.
    assert client._panel_identity([greedy], binding, budget, "endpoint") == (
        "8351042dae53e3f62815db723c426bab21c413308cfea7e78ab9e93f794ed80b"
    )
    assert client._digest(client._request(greedy, binding, budget)) == (
        "20cd289bc5208124f4ad9bc9f3475eb89c3e5fee01991de455f495d5df877a46"
    )
    example = sampling.examples()[0]
    tasks = [sampling.task(example, 1.0, i) for i in range(2)]
    assert len({client._digest(client._request(t, binding, budget)) for t in tasks}) == 2
    assert client._request(tasks[0], binding, budget)["seed"] != client._request(tasks[1], binding, budget)["seed"]
    calls = []

    async def transport(route, body):
        if route == "/models":
            return {"data": [{"id": binding.api_model}]}
        calls.append(body)
        return {
            "choices": [{"message": {"content": "<think>secret</think>42"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7},
        }

    path = tmp_path / "rows.jsonl"
    asyncio.run(client.run(tasks, binding, budget, "endpoint", path, transport))
    lines = path.read_text().splitlines()
    assert len(lines) == 2 and "secret" not in path.read_text()
    path.write_text(lines[0] + "\n")
    calls.clear()
    rows = asyncio.run(client.run(tasks, binding, budget, "endpoint", path, transport))
    assert len(calls) == 1 and len(rows) == 2 and all(r["answer"] == "42" for r in rows.values())
    changed = [replace(tasks[0], seed=tasks[0].seed + 1), tasks[1]]
    with pytest.raises(ValueError, match="mismatched"):
        client.load_rows(path, changed, binding, budget, "endpoint")
    with pytest.raises(ValueError, match="mismatched"):
        client.load_rows(path, tasks, binding, budget, "other endpoint")


def test_summary_strict_scores_and_four_draw_groups():
    examples = sampling.examples()
    rows = {}
    for example in examples:
        for temperature in sampling.TEMPERATURES:
            for draw in range(32):
                # One exact success and one foil per case; a length stop with exact text fails.
                answer = example.target if draw in (0, 2) else example.foil if draw == 1 else "other"
                rows[sampling.task(example, temperature, draw).id] = {
                    "answer": answer,
                    "finish_reason": "length" if draw == 2 else "stop",
                    "flags": {},
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                }
    result = sampling.summarize(rows, examples)
    cell = result["locked"]["1.0"]
    assert cell["correct"] == 12 and cell["foil"] == 12 and cell["length_stops"] == 12
    assert cell["pass_at_k"] == pytest.approx({"1": 1 / 32, "4": 4 / 32, "16": 1 / 2, "32": 1})
    assert cell["mixed_groups_of_four"] == 12 and cell["all_wrong_groups_of_four"] == 84
    assert cell["all_wrong_32"] == 0 and cell["total_tokens"] == 12 * 32 * 30
    assert result["both"]["both"]["correct"] == 48
    del rows[next(iter(rows))]
    with pytest.raises(ValueError, match="complete"):
        sampling.summarize(rows, examples)


def test_frozen_selection_covers_strata_and_unique_seeds():
    examples = sampling.examples()
    assert Counter(e.stratum for e in examples if e.panel == "locked") == {
        f"{level}/{direction}": 2 for level in ("lower", "medium", "upper") for direction in ("increase", "decrease")
    }
    assert sorted(Counter(e.stratum for e in examples if e.panel == "permit").values()) == [3, 3, 3, 3]
    tasks = [t for panel in sampling.panels() if panel.name != "greedy" for t in panel.tasks]
    assert len(tasks) == len({t.id for t in tasks}) == len({t.seed for t in tasks}) == 1536


def test_greedy_control_scores_same_prompts_as_sampled():
    examples = sampling.examples()
    panel = next(p for p in sampling.panels() if p.name == "greedy")
    by_id = {t.id: t for t in panel.tasks}
    rows = {}
    for e in examples:
        greedy = sampling.greedy_task(e)
        assert by_id[greedy.id].messages == sampling.task(e, 1.0, 0).messages
        rows[greedy.id] = {
            "answer": e.target if e.panel == "locked" else e.foil,
            "finish_reason": "stop",
            "flags": {},
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
        }
    summary = sampling.summarize_greedy(rows, examples)
    assert summary["locked"]["correct"] == 12
    assert summary["permit"]["foil"] == 12
    assert summary["both"]["total_tokens"] == 24 * 30
