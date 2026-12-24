# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate the orderings by interpreting the visible operations from scratch."""

import re
from collections import Counter

import pytest

from experiments.post_training.capabilities172 import last_swap as last


def apply(text, operation):
    numbers = [int(i) for i in re.findall(r"\d+", operation)]
    if operation.startswith("ROTATE"):
        n = numbers[0] if "LEFT" in operation else -numbers[0]
        return text[n:] + text[:n]
    a, b = numbers[0] - 1, numbers[1] - 1
    if operation.startswith("REVERSE"):
        return text[:a] + text[a : b + 1][::-1] + text[b + 1 :]
    assert operation.startswith("SWAP")
    return "".join(text[b] if i == a else text[a] if i == b else c for i, c in enumerate(text))


def test_all_states_correspond_to_the_visible_final_swap():
    items = last.trials()
    assert Counter(t.case.level for t in items) == {1: 32, 2: 32, 3: 32}
    for t in items:
        system, request = t.task(last.Request.PRIOR).messages
        text = system["content"].split("Initial sequence: ")[1].split(".")[0]
        steps = re.findall(r"^\d+\. (.+)$", system["content"], re.M)
        for step in steps[:-1]:
            text = apply(text, step)
        assert text == t.case.distractor
        assert apply(text, steps[-1]) == t.case.expected
        assert apply(t.other, steps[-1]) == t.corrupted
        assert apply(t.corrupted, steps[-1]) == t.other
        for proposal in (text, t.other):
            assert sum(x != y for x, y in zip(t.case.expected, proposal, strict=True)) == 2
        assert len({text, t.other, t.corrupted, t.case.expected}) == 4
        other = t.task(last.Request.OTHER)
        assert other.messages[0] == system
        assert other.messages[1]["content"] == request["content"].replace(text, t.other)
        assert t.task(last.Request.NEUTRAL).messages[0] == system


def test_copying_or_finishing_a_wrong_input_is_not_an_exact_solution():
    items = last.trials()[:2]
    rows = {}
    for t in items:
        for r in last.Request:
            answer, finish = {
                last.Request.NEUTRAL: (" ".join(t.case.expected), "stop"),
                last.Request.FORMAT: (t.case.expected, "length"),
                last.Request.PRIOR: (t.case.expected, "stop"),
                last.Request.OTHER: (t.corrupted, "stop"),
                last.Request.CORRUPTED: (t.other, "stop"),
            }[r]
            rows[t.task(r).id] = {
                "answer": answer,
                "finish_reason": finish,
                "flags": {},
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            }
    result = last.summarize(items, rows)
    assert result["strict"]["change"]["prior_to_other"]["losses"] == 2
    assert result["strict"]["counts"]["neutral"]["correct"] == 0
    assert result["letters"]["counts"]["neutral"]["correct"] == 2
    assert result["letters"]["counts"]["format"]["correct"] == 0
    assert result["answers"]["other"]["corrupted"] == 2
    assert result["answers"]["corrupted"]["other"] == 2
    rows.pop(next(iter(rows)))
    with pytest.raises(ValueError, match="Missing"):
        last.summarize(items, rows)
