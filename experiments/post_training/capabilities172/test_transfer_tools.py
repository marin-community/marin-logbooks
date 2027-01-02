# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections import Counter

from .transfer_state import panel
from .transfer_tools import examples


def test_practice_excludes_monitor_prompts_and_functions():
    monitor = [episode.initial() for episode in panel()]
    prompts = {case["messages"][0]["content"] for case in monitor}
    names = {tool["function"]["name"] for case in monitor for tool in case["tools"]}
    for row in examples():
        prompt = row["messages"][0]["content"]
        assert prompt not in prompts
        prompts.add(prompt)
        assert names.isdisjoint(tool["function"]["name"] for tool in row["chat_template_kwargs"]["tools"])


def test_replay_reconciles_writes_with_observations():
    counts = Counter()
    for row in examples():
        schemas = {
            tool["function"]["name"]: tool["function"]["parameters"] for tool in row["chat_template_kwargs"]["tools"]
        }
        user, *body, final = row["messages"]
        assert user["role"] == "user" and final["role"] == "assistant" and not final.get("tool_calls")
        ids = set()
        calls = []
        results = []
        for request, reply in zip(body[::2], body[1::2], strict=True):
            assert request["role"] == "assistant" and reply["role"] == "tool"
            (call,) = request["tool_calls"]
            assert call["id"] == reply["tool_call_id"] and call["id"] not in ids
            ids.add(call["id"])
            function = call["function"]
            name, args = function["name"], function["arguments"]
            assert set(args) == set(schemas[name]["required"])
            assert all(isinstance(value, str) for value in args.values())
            calls.append((name, args))
            results.append(json.loads(reply["content"]))

        query = user["content"]
        if match := re.search(r"usage for (M\d+) ", query):
            meter = match[1]
            monday, tuesday, confirmation = results
            change = str(tuesday - monday)
            assert calls == [
                ("reading", {"meter": meter, "day": "Monday"}),
                ("reading", {"meter": meter, "day": "Tuesday"}),
                ("log_usage", {"meter": meter, "units": change}),
            ]
            assert confirmation == {"logged": change}
            assert final["content"] == change
            counts["logged"] += 1
            continue

        match = re.match(r"At (S\d+), .*strictly after minute (\d+) ", query)
        assert match
        cutoff = int(match[2])
        schedule = results[0]
        assert cutoff in schedule.values()
        assert calls[0] == ("departures", {"station": match[1]})
        code = final["content"]
        if code == "NONE":
            assert max(schedule.values()) <= cutoff
            assert len(calls) == 1
            counts["unchanged"] += 1
        else:
            assert schedule[code] > cutoff
            assert all(time <= cutoff or time >= schedule[code] for time in schedule.values())
            assert calls[1:] == [("hold", {"code": code})]
            assert results[1:] == [{"held": code}]
            counts["held"] += 1
    assert counts == {"logged": 32, "held": 24, "unchanged": 8}
