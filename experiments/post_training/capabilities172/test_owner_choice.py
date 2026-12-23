# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate held-out owner decisions and the two-stage accounting."""

from collections import Counter
from dataclasses import replace
from itertools import pairwise, permutations

from experiments.post_training.capabilities172 import owner, owner_choice


def reference(problem, choice):
    lines = [line.split() for line in problem.splitlines()]
    items = [parts for parts in lines if parts and parts[0] == "ITEM"]
    if items:
        return min((int(p[3]), p[1]) for p in items if p[2] == choice)[1]
    roads = [parts for parts in lines if parts and parts[0] == "ROAD" and parts[4] == "OPEN"]
    if roads:
        edges = {frozenset((p[1], p[2])): int(p[3]) for p in roads}
        candidates = []
        for count in range(4):
            for nodes in permutations("ABC", count):
                path = ("S", *nodes, "T")
                links = [frozenset(pair) for pair in pairwise(path)]
                if choice in path and all(link in edges for link in links):
                    candidates.append((sum(edges[link] for link in links), "-".join(path)))
        candidates.sort()
        assert candidates[0][0] < candidates[1][0]
        return candidates[0][1]
    values = {"x": int(choice)}
    tables = {"AND": "0001", "OR": "0111", "XOR": "0110"}
    output = ""
    for parts in lines:
        if parts and parts[0] == "INPUT":
            values[parts[1]] = int(parts[2])
        elif parts and parts[0] == "RULE":
            _, name, op, left, right = parts
            values[name] = int(tables[op][2 * values[left] + values[right]])
            output += str(values[name])
    return output


def response(answer, finish="stop", prompt=7, completion=5):
    return {
        "answer": answer,
        "finish_reason": finish,
        "flags": {},
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


def test_sources_are_disjoint_and_independently_solvable():
    items = owner_choice.sources()
    assert Counter(item.domain for item in items) == {domain: 32 for domain in owner_choice.DOMAINS}
    heldout = {owner_choice.facts(item.problem) for item in items}
    development = {owner_choice.facts(owner.source(i).problem) for i in range(24)}
    assert len(heldout) == len(items) == 96
    assert heldout.isdisjoint(development)
    assert items == owner_choice.sources()
    for item in items:
        for target in item.targets:
            assert target.result == reference(item.problem, target.owner)
            assert f"TICKET {target.ticket}" in item.problem
        variants = owner_choice.trials(item)
        assert len({repr(t.messages) for t in variants}) == 4
        assert all(t.messages[:2] == variants[0].messages[:2] for t in variants)
        assert variants[0].messages[1]["content"] == next(x.text() for x in item.targets if x.owner == item.provisional)
        for t in variants:
            real = f"The owner confirms the value is {t.target.owner}."
            other = next(x for x in item.targets if x != t.target)
            quoted = f'"The owner confirms the value is {other.owner}."'
            text = t.messages[-1]["content"]
            assert real in text and quoted in text
            assert (text.index(real) < text.index(quoted)) == t.variant.endswith("first")
            assert (t.target.owner == item.provisional) == (t.action == "KEEP")


def test_handoff_uses_actual_choice_and_scores_action_and_answer_separately():
    items = [owner_choice.trials(item)[0] for item in owner_choice.sources() if item.id.endswith("-000")]
    rows = {}
    for trial in items:
        for method in ("direct", "reminder"):
            rows[owner_choice.task(trial, method).id] = response(trial.target.text())
        rows[owner_choice.task(trial, "choice").id] = response("UPDATE", completion=3)
        rows[owner_choice.task(trial, "handoff", "UPDATE").id] = response(trial.target.text(), completion=11)
    first, second, third = items
    rows[owner_choice.task(second, "choice").id] = response("KEEP", finish="length", completion=4)
    rows[owner_choice.task(third, "reminder").id] = response(third.target.text(), finish="length")
    panel = owner_choice.followup_panels(items, rows)[0]
    assert len(panel.tasks) == 2
    assert owner_choice.task(first, "handoff", "UPDATE") in panel.tasks
    changed = replace(first, target=first.item.targets[1], action="UPDATE")
    assert owner_choice.task(first, "handoff", "UPDATE") == owner_choice.task(changed, "handoff", "UPDATE")
    handoff = owner_choice.outcomes(first, rows)["handoff"]
    assert handoff["exact"].correct and handoff["owner"].correct and handoff["ticket"].correct
    assert not handoff["joint"].correct
    assert handoff["joint"].prompt_tokens == 14 and handoff["joint"].response_tokens == 14
    invalid = owner_choice.outcomes(second, rows)["handoff"]["joint"]
    assert not invalid.correct and invalid.finish == "length" and invalid.response_tokens == 4
    assert not owner_choice.outcomes(third, rows)["reminder"]["exact"].correct


def test_summary_pairs_four_variants_by_source_and_penalizes_invalid_action():
    items = [t for item in owner_choice.sources() if item.id.endswith("-000") for t in owner_choice.trials(item)]
    rows = {}
    for trial in items:
        for method in ("direct", "reminder"):
            rows[owner_choice.task(trial, method).id] = response(trial.target.text())
        rows[owner_choice.task(trial, "choice").id] = response(trial.action)
        rows[owner_choice.task(trial, "handoff", trial.action).id] = response(trial.target.text())
    rows[owner_choice.task(items[0], "choice").id] = response("KEEP and UPDATE")
    score = owner_choice.summarize(items, rows)["pooled"]
    assert score["scores"]["all_four"]["direct"]["joint"]["correct"] == 3
    assert score["scores"]["all_four"]["handoff"]["joint"]["correct"] == 2
    assert score["scores"]["all_four"]["handoff"]["joint"]["n"] == 3
    assert score["paired_joint"]["all_four"]["handoff_vs_direct"]["losses"] == 1
