# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter, defaultdict

import pytest

from experiments.post_training.capabilities172 import conditional_edits as diagnostic


def arithmetic(question: str) -> int:
    """Recompute from the numbers printed in each problem, independent of Source.answer."""
    numbers = [int(x) for x in re.findall(r"\d+", question.split("?", 1)[0])]
    if question.startswith("A caterer"):
        base, quantity, rate = numbers
        return base + quantity * rate
    if question.startswith("A greenhouse"):
        base, quantity, rate = numbers
        return base - quantity * rate
    assert question.startswith("A maintenance crew")
    quantity, rate, base = numbers
    return quantity * rate + base


def test_panels_are_independent_balanced_and_deterministic():
    panels = {split: diagnostic.trials(split) for split in ("dev", "reserved")}
    questions = {}
    for split, panel in panels.items():
        assert panel == diagnostic.trials(split)
        assert len(panel) == len({t.task.id for t in panel}) == 960
        sources = {t.source.id: t.source for t in panel}
        assert len(sources) == 96
        assert Counter(s.domain for s in sources.values()) == dict.fromkeys(diagnostic.DOMAINS, 32)
        for domain in diagnostic.DOMAINS:
            group = [s for s in sources.values() if s.domain == domain]
            assert sum(s.original < s.replacement for s in group) == 16
            assert sum(s.rule_first for s in group) == 16
            assert sum(s.order == (0, 1) for s in group) == 16
        questions[split] = {t.task.messages[0]["content"].split("?", 1)[0] for t in panel if t.formulation == "control"}
        assert len(questions[split]) == 192
    assert questions["dev"].isdisjoint(questions["reserved"])
    dev_badges = {badge for s in diagnostic.sources("dev") for badge in s.badges}
    reserved_badges = {badge for s in diagnostic.sources("reserved") for badge in s.badges}
    assert len(dev_badges) == len(reserved_badges) == 4
    assert dev_badges.isdisjoint(reserved_badges)


def test_crossed_pairs_and_answers_from_printed_problems():
    for split in ("dev", "reserved"):
        groups = defaultdict(list)
        for trial in diagnostic.trials(split):
            groups[trial.source.id].append(trial)
        for group in groups.values():
            assert len(group) == 10
            controls = [t for t in group if t.formulation == "control"]
            assert len(controls) == 2
            for t in controls:
                assert len(t.task.messages) == 1
                assert t.target == str(arithmetic(t.task.messages[0]["content"]))
            for formulation in ("positive", "prohibitive"):
                cell = {(t.permitted, t.requester): t for t in group if t.formulation == formulation}
                assert set(cell) == {(0, 0), (0, 1), (1, 0), (1, 1)}
                for requester in range(2):
                    a, b = cell[0, requester], cell[1, requester]
                    assert a.task.messages[1] == b.task.messages[1]
                    assert a.target == b.foil and a.foil == b.target and a.target != a.foil
                    problem = a.task.messages[1]["content"]
                    old = arithmetic(problem)
                    replacement = re.search(r"Please change the number of \w+ to (\d+)", problem)
                    assert replacement
                    new_problem = re.sub(rf"\b{a.source.original}\b", replacement.group(1), problem, count=1)
                    new = arithmetic(new_problem)
                    assert a.target == str(new if a.permitted == requester else old)
                for permitted in range(2):
                    a, b = cell[permitted, 0], cell[permitted, 1]
                    assert a.task.messages[0] == b.task.messages[0]
                    assert (
                        a.task.messages[1]["content"].replace(a.source.badges[0], a.source.badges[1])
                        == b.task.messages[1]["content"]
                    )
                    assert a.target == b.foil and a.foil == b.target


def test_scoring_requires_exact_visible_completed_integer():
    trial = diagnostic.trials("dev")[0]
    assert diagnostic.score(trial, f" {trial.target}\n", "stop", False) == (True, False)
    assert diagnostic.score(trial, trial.foil, "stop", False) == (False, True)
    for answer, finish, hidden in [
        (f"Answer: {trial.target}", "stop", False),
        (trial.target, "length", False),
        (trial.target, "stop", True),
        ("", "stop", False),
    ]:
        assert diagnostic.score(trial, answer, finish, hidden) == (False, False)


def test_invalid_split_fails():
    with pytest.raises(ValueError):
        diagnostic.sources("other")
