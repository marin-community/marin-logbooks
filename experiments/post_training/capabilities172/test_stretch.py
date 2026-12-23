# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Independent correctness and split checks for the stretch panel."""

import collections
import re

from experiments.post_training.capabilities172 import core_tasks, study
from experiments.post_training.capabilities172.stretch import cases


def independent_answer(case: core_tasks.CoreCase) -> str:
    """Solve from the visible prompt without consulting the expected answer."""
    question = case.question
    if case.domain == "arithmetic":
        opening = {account: int(value) for account, value in re.findall(r"([A-Z]{5})=(\d+)", question)}
        entries = re.findall(r"(?m)^\d+\. (.+)$", question)
        for entry in entries:
            tokens = entry.split()
            operation = tokens[0]
            if operation == "ADD":
                opening[tokens[3]] += int(tokens[1])
            elif operation == "SUBTRACT":
                opening[tokens[3]] -= int(tokens[1])
            elif operation == "TRANSFER":
                amount, source, destination = int(tokens[1]), tokens[3], tokens[5]
                opening[source] -= amount
                opening[destination] += amount
            else:
                opening[tokens[1]] *= int(tokens[3])
        target = re.search(r"ending balance of ([A-Z]{5})", question).group(1)
        return str(opening[target])
    if case.domain == "lookup":
        links = dict(re.findall(r"([A-Z]{6}) => ([A-Z]{6})", question))
        target = re.search(r"Starting at ([A-Z]{6})", question).group(1)
        joins = int(re.search(r"exactly (\d+) times", question).group(1))
        for _ in range(joins):
            target = links[target]
        return target
    if case.domain == "ordering":
        value = list(re.search(r"Initial sequence: ([A-Z]+)", question).group(1))
        for line in re.findall(r"\d+\. (.+)", question):
            if match := re.fullmatch(r"ROTATE LEFT (\d+)", line):
                amount = int(match.group(1))
                value = value[amount:] + value[:amount]
            elif match := re.fullmatch(r"ROTATE RIGHT (\d+)", line):
                amount = int(match.group(1))
                value = value[-amount:] + value[:-amount]
            elif match := re.fullmatch(r"REVERSE POSITIONS (\d+) THROUGH (\d+)", line):
                first, last = map(int, match.groups())
                value[first - 1 : last] = reversed(value[first - 1 : last])
            else:
                first, second = map(int, re.search(r"SWAP POSITIONS (\d+) AND (\d+)", line).groups())
                value[first - 1], value[second - 1] = value[second - 1], value[first - 1]
        return "".join(value)
    events = []
    for timestamp, event in re.findall(r"(\d\d:\d\d) (SET [A-Z0-9]+ TO [A-Z]+|CANCEL [A-Z0-9]+)", question):
        events.append((timestamp, event))
    target = re.search(r"what code is assigned to ([A-Z0-9]+)\?", question).group(1)
    value = "NONE"
    for _, event in sorted(events):
        if match := re.fullmatch(r"SET ([A-Z0-9]+) TO ([A-Z]+)", event):
            if match.group(1) == target:
                value = match.group(2)
        elif match := re.fullmatch(r"CANCEL ([A-Z0-9]+)", event):
            if match.group(1) == target:
                value = "NONE"
    return value


def test_stretch_panel_counts_answers_and_distractors():
    for split, per_cell in (("dev", 8), ("heldout", 16)):
        panel = cases(split)
        assert len(panel) == per_cell * len(core_tasks.DOMAINS) * 3
        assert len({case.case_id for case in panel}) == len(panel)
        assert len({case.question for case in panel}) == len(panel)
        counts = collections.Counter((case.domain, case.level) for case in panel)
        assert set(counts) == {(domain, level) for domain in core_tasks.DOMAINS for level in (1, 2, 3)}
        assert set(counts.values()) == {per_cell}
        for case in panel:
            assert case.domain in core_tasks.DOMAINS
            assert case.level in (1, 2, 3)
            assert len(case.question.split()) < 800
            assert independent_answer(case) == case.expected
            assert case.expected.isalnum()
            assert case.distractor.isalnum()
            assert case.distractor != case.expected
            assert study.grade(case, "direct", case.expected, "stop")["correct"]
            assert not study.grade(case, "direct", case.distractor, "stop")["correct"]
            assert study.grade(case, "direct", case.distractor, "stop")["distractor"]
            if case.domain == "arithmetic":
                target = re.search(r"ending balance of ([A-Z]{5})", case.question).group(1)
                target_events = sum(target in line.split() for line in re.findall(r"(?m)^\d+\. (.+)$", case.question))
                assert target_events == (3, 6, 8)[case.level - 1]
            elif case.domain == "lookup":
                assert int(re.search(r"The route has (\d+) joins", case.question).group(1)) == (4, 5, 7)[case.level - 1]
            elif case.domain == "ordering":
                sequence = re.search(r"Initial sequence: ([A-Z]+)", case.question).group(1)
                assert len(sequence) == (6, 8, 10)[case.level - 1]
                assert len(set(sequence)) == len(sequence)
            else:
                items = re.search(r"Items ([A-Z0-9, ]+) have", case.question).group(1).split(", ")
                assert len(items) == case.level + 1


def test_stretch_inputs_do_not_overlap_core_inputs():
    core_questions = {case.question for split in ("dev", "heldout") for case in core_tasks.cases(split)}
    dev, heldout = cases("dev"), cases("heldout")
    stretch_questions = {case.question for case in (*dev, *heldout)}
    assert not core_questions & stretch_questions
    assert {case.question for case in dev}.isdisjoint(case.question for case in heldout)


def test_deterministic_generation_and_invalid_split():
    assert cases("dev") == cases("dev")
    assert cases("heldout") == cases("heldout")
    try:
        cases("test")
    except ValueError as error:
        assert "Unknown split" in str(error)
    else:
        raise AssertionError("Unknown split was accepted")
