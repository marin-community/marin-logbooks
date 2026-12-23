# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify short projects using independent orders for each trade."""

import itertools
import re
from collections import Counter
from graphlib import CycleError, TopologicalSorter

from experiments.post_training.capabilities172 import materialize


def _finish(text: str) -> int:
    breaks = {
        name: (int(first), int(last))
        for name, first, last in re.findall(r"Break for (\w+) runs from minute (\d+) to minute (\d+)\.", text)
    }
    rows = re.findall(r"([A-Z]) needs (\w+) for (\d+) min\. Prerequisites are ([^.]+)\.", text)
    assert 3 <= len(rows) <= 5
    trade = {name: t for name, t, _, _ in rows}
    duration = {name: int(length) for name, _, length, _ in rows}
    prior = {name: set(re.findall("[A-Z]", parents)) for name, _, _, parents in rows}
    assert set(trade.values()) == breaks.keys()
    if "Tasks of the same trade cannot overlap." in text:
        orders = [list(itertools.permutations(j for j in trade if trade[j] == t)) for t in breaks]
    else:
        assert "Tasks of the same trade may overlap." in text
        orders = []
    candidates = []
    for schedule in itertools.product(*orders):
        edges = {j: parents.copy() for j, parents in prior.items()}
        for order in schedule:
            for before, after in itertools.pairwise(order):
                edges[after].add(before)
        try:
            traversal = list(TopologicalSorter(edges).static_order())
        except CycleError:
            continue
        done: dict[str, int] = {}
        for job in traversal:
            start = max((done[k] for k in edges[job]), default=0)
            a, b = breaks[trade[job]]
            if max(a, start) < min(b, start + duration[job]):
                start = b
            done[job] = start + duration[job]
        candidates.append(max(done.values()))
    return min(candidates)


def test_project_rules_on_matched_problems_and_retained_direct_tasks():
    base, choice, crew, pool = [
        materialize._training_tasks(materialize.ARMS[arm]) for arm in ("direct2", "choice", "crew", "pool")
    ]
    seen = set()
    for start in range(0, len(base), 128):
        counts = Counter()
        for i in range(start, start + 128):
            if choice[i] == base[i]:
                assert crew[i] == pool[i] == base[i]
                counts["preserved"] += 1
                continue
            (prompt,) = crew[i].context.events
            (alternate,) = pool[i].context.events
            assert prompt.content and alternate.content
            assert prompt.content not in seen
            seen.add(prompt.content)
            assert prompt.content.splitlines()[1:] == alternate.content.splitlines()[1:]
            assert "cannot overlap." in prompt.content
            first = _finish(prompt.content)
            second = _finish(alternate.content)
            assert [str(first)] == list(crew[i].grader.parameters["expected"])
            assert [str(second)] == list(pool[i].grader.parameters["expected"])
            if crew[i] != pool[i]:
                counts["switched"] += 1
                assert "may overlap." in alternate.content
                assert second <= first
                counts["different"] += int(first != second)
        assert (counts["preserved"], counts["switched"]) == (64, 32)
        assert 0 < counts["different"] < counts["switched"]
