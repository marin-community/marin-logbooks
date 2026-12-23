# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Independent correctness, size, and split checks for the practice generator."""

import collections
import re

from experiments.post_training.capabilities172 import core_tasks, stretch
from experiments.post_training.capabilities172.practice import cases


def independent_answer(case: core_tasks.CoreCase) -> str:
    """Solve the prompt from its visible records, without consulting expected."""
    question = case.question
    if case.domain == "arithmetic":
        target = re.search(r"net cents due on ([A-Z0-9]+)\?", question).group(1)
        total = 0
        lines = re.findall(
            r"Invoice ([A-Z0-9]+), line ([A-Z0-9]+): (purchase|return) (\d+) units at (\d+) cents per unit\.",
            question,
        )
        for invoice, _, kind, quantity, price in lines:
            if invoice == target:
                amount = int(quantity) * int(price)
                total += amount if kind == "purchase" else -amount
        return str(total)
    if case.domain == "lookup":
        links = re.findall(
            r"(cabinet|folder|drawer|bin) ([A-Z0-9]+) contains (folder|drawer|bin|asset) ([A-Z0-9]+)", question
        )
        redirects = {left: right for _, left, _, right in links}
        current = re.search(r"Start in cabinet ([A-Z0-9]+)", question).group(1)
        hops = int(re.search(r"exactly (\d+) links", question).group(1))
        for _ in range(hops):
            current = redirects[current]
        return current
    if case.domain == "ordering":
        current = list(re.search(r"slots containing ([A-Z]+)", question).group(1))
        passes = re.findall(r"Pass \d+: ([\d,]+)", question)
        for positions in passes:
            current = [current[int(position) - 1] for position in positions.split(",")]
        return "".join(current)
    target = re.search(r"active for object ([A-Z0-9]+)\?", question).group(1)
    state = "NONE"
    edits = re.findall(
        r"revision (\d+): object ([A-Z0-9]+) set ([A-Z0-9]+)|revision (\d+): object ([A-Z0-9]+) retire\.",
        question,
    )
    events = []
    for set_revision, set_object, value, retire_revision, retire_object in edits:
        if set_revision:
            events.append((int(set_revision), set_object, value))
        else:
            events.append((int(retire_revision), retire_object, "NONE"))
    for _, item, value in sorted(events):
        if item == target:
            state = value
    return state


def test_practice_cases_are_independently_solved_and_have_valid_wrong_answers():
    panel = cases(172)
    assert len(panel) == 4096
    assert len({case.case_id for case in panel}) == len(panel)
    assert len({case.question for case in panel}) == len(panel)
    assert set(collections.Counter(case.domain for case in panel).values()) == {1024}
    counts = collections.Counter((case.domain, case.level) for case in panel)
    assert set(counts) == {(domain, level) for domain in core_tasks.DOMAINS for level in (1, 2, 3)}
    for domain in core_tasks.DOMAINS:
        assert [counts[domain, level] for level in (1, 2, 3)] == [512, 307, 205]
    for case in panel:
        assert case.question.endswith(("?", "."))
        assert len(case.question.split()) < 400
        assert independent_answer(case) == case.expected
        assert case.expected.isalnum()
        assert case.distractor.isalnum()
        assert case.expected != case.distractor


def test_practice_prompts_do_not_duplicate_evaluation_prompts():
    practice = {case.question for case in cases(172)}
    evaluation = {
        case.question for split in ("dev", "heldout") for case in (*core_tasks.cases(split), *stretch.cases(split))
    }
    assert practice.isdisjoint(evaluation)


def test_seed_controls_reproducible_independent_practice_pools():
    first, repeat, other_seed = cases(172), cases(172), cases(173)
    assert first == repeat
    assert {case.question for case in first}.isdisjoint(case.question for case in other_seed)
