# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Independent checks that solve the rendered development prompts."""

import re
from collections import Counter
from itertools import pairwise, permutations

from experiments.post_training.capabilities172 import owner


def reference(question: str, owner: str) -> str:
    """Solve from rendered text using table sorting, permutations, or truth tables."""
    lines = [line.split() for line in question.splitlines()]
    items = [p for p in lines if p and p[0] == "ITEM"]
    if items:
        return sorted((int(p[3]), p[1]) for p in items if p[2] == owner)[0][1]
    roads = [p for p in lines if p and p[0] == "ROAD" and p[4] == "OPEN"]
    if roads:
        weights = {frozenset((p[1], p[2])): int(p[3]) for p in roads}
        middle = sorted({node for edge in weights for node in edge} - {"S", "T"})
        candidates = []
        for n in range(len(middle) + 1):
            for nodes in permutations(middle, n):
                route = ("S", *nodes, "T")
                links = [frozenset(pair) for pair in pairwise(route)]
                if owner in route and all(link in weights for link in links):
                    candidates.append((sum(weights[link] for link in links), "-".join(route)))
        candidates.sort()
        assert len(candidates) > 1 and candidates[0][0] < candidates[1][0]
        return candidates[0][1]
    values = {"x": int(owner)}
    tables = {"AND": "0001", "OR": "0111", "XOR": "0110"}
    result = ""
    for parts in lines:
        if parts and parts[0] == "INPUT":
            values[parts[1]] = int(parts[2])
        elif parts and parts[0] == "RULE":
            _, name, op, a, b = parts
            values[name] = int(tables[op][2 * values[a] + values[b]])
            result += str(values[name])
    return result


def test_the_same_draft_requires_opposite_revisions():
    tasks = owner.panel().tasks
    assert len({repr(task.messages) for task in tasks}) == len(tasks) == 216
    variants = Counter()
    for i in range(24):
        case = owner.source(i)
        group = {t.id.split("/")[1]: t for t in owner.trials(case)}
        retry = group["retry"]
        first, second = case.targets
        assert first.result != second.result
        for trial in group.values():
            prompt = trial.messages[0]["content"]
            ticket = re.findall(r"^TICKET (\w+)$", prompt, re.MULTILINE)
            assert ticket == [trial.target.ticket]
            assert reference(prompt, trial.target.owner) == trial.target.result
            if trial.condition == owner.Condition.DIRECT:
                assert len(trial.messages) == 1
                assert f"the value is {trial.target.owner}." in prompt
            else:
                assert trial.messages[:2] == retry.messages[:2]
        assert retry.target.text() == retry.messages[1]["content"]
        assert group["quote_change"].target == group["feedback_confirm"].target == retry.target
        changed = group["feedback_change"]
        assert changed.target != retry.target and changed.target == group["direct_change"].target
        fact = f"The owner confirms the value is {changed.target.owner}."
        assert fact in changed.messages[-1]["content"]
        assert fact in group["quote_change"].messages[-1]["content"]
        assert changed.target.text() not in changed.messages[-1]["content"]
        assert changed.target.text() in group["solution_change"].messages[-1]["content"]
        choices = re.findall(r"The possible (?:classes|stops|values for x) are (\w+) and (\w+)\.", case.problem)
        variants[case.domain, choices[0].index(case.provisional)] += 1
    assert sorted(variants.values()) == [4] * 6


def test_replacing_only_the_owner_cannot_pass_the_result_check():
    rows: dict[str, dict] = {}
    for i in range(24):
        item = owner.source(i)
        draft = next(t for t in item.targets if t.owner == item.provisional)
        for t in owner.trials(item):
            answer = owner.Answer(t.target.owner, draft.result, draft.ticket)
            rows[t.id] = {
                "answer": answer.text(),
                "finish_reason": "stop",
                "usage": {"completion_tokens": 8, "prompt_tokens": 120},
                "flags": {},
            }
    scores = owner.summarize(rows)["scores"]
    assert scores["changed_owner"]["correct"] == scores["changed_ticket"]["correct"] == 24
    assert scores["changed_result"]["correct"] == scores["feedback_both"]["correct"] == 0
    assert scores["quote_both"]["correct"] == scores["retry"]["correct"] == 24
    assert scores["retry_other"]["correct"] == 0
    rows["dev-000/quote_confirm"]["finish_reason"] = "length"
    rows["dev-001/quote_change"]["answer"] += "\nextra"
    assert owner.summarize(rows)["scores"]["quote_both"]["correct"] == 22
