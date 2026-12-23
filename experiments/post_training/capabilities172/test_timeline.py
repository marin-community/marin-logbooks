# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter, defaultdict
from itertools import product

from experiments.post_training.capabilities172.timeline import cases


# Parse the rendered journal independently, then simulate the visible operations.
def read_journal(question):
    lines = question.splitlines()
    query = re.fullmatch(r"After all events, what code is assigned to (\w+)\?", lines[-1])
    assert query is not None
    target = query[1]
    events = []
    for line in lines[1:-1]:
        match = re.fullmatch(r"(\d\d:\d\d) (SET|CANCEL) (\w+)(?: TO (\w+))?", line)
        assert match is not None
        time, action, item, value = match.groups()
        assert (action == "SET") == (value is not None)
        events.append((time, action, item, value))
    assert len({event[0] for event in events}) == len(events)
    return target, events


def evaluate(events, target):
    state = {}
    for _, action, item, value in events:
        state[item] = value if action == "SET" else None
    return state.get(target) or "NONE"


def test_crossed_families_and_independent_answers():
    panel = cases()
    assert len(panel) == 864
    assert len({case.case_id for case in panel}) == len(panel)
    families = defaultdict(list)
    for case in panel:
        families[case.family_id].append(case)
    assert len(families) == 96
    assert Counter(group[0].level for group in families.values()) == {1: 32, 2: 32, 3: 32}
    labels = ("set_a", "set_b", "cancel")
    for group in families.values():
        assert {(c.latest_event, c.last_displayed_event) for c in group} == set(product(labels, repeat=2))
        parsed = [(c, *read_journal(c.question)) for c in group]
        reference = parsed[0][2]
        reference_target = parsed[0][1]
        reference_lines = parsed[0][0].question.splitlines()
        target_slots = [i for i, event in enumerate(reference) if event[2] == reference_target]
        assert len(target_slots) == 3
        target_events = [event for event in reference if event[2] == reference_target]
        assert Counter(event[1] for event in target_events) == {"SET": 2, "CANCEL": 1}
        assert len({event[3] for event in target_events if event[1] == "SET"}) == 2
        label_answers = {c.latest_event: c.expected for c in group}
        assert len(set(label_answers.values())) == 3
        for case, target, events in parsed:
            assert target == reference_target
            assert case.question.splitlines()[0] == reference_lines[0]
            assert case.question.splitlines()[-1] == reference_lines[-1]
            assert len(events) == case.event_count == {1: 4, 2: 7, 3: 10}[case.level]
            assert [i for i, event in enumerate(events) if event[2] == target] == target_slots
            assert [event for event in events if event[2] != target] == [
                event for event in reference if event[2] != target
            ]
            assert sorted(event[0] for event in events if event[2] == target) == sorted(
                event[0] for event in target_events
            )
            assert sorted(event[1:] for event in events if event[2] == target) == sorted(
                event[1:] for event in target_events
            )
            assert case.expected == label_answers[case.latest_event]
            assert case.physical_answer == label_answers[case.last_displayed_event]
            assert case.expected == evaluate(sorted(events), target)
            assert case.physical_answer == evaluate(events, target)
            assert (case.expected == "NONE") == (case.latest_event == "cancel")
            assert (case.physical_answer == "NONE") == (case.last_displayed_event == "cancel")
            assert (case.expected == case.physical_answer) == (case.latest_event == case.last_displayed_event)
    assert len({c.question for c in panel}) == len(panel)


def test_simulator_cancellation_and_restoration():
    target = "ITEM"
    events = [("08:01", "SET", target, "ALPHA"), ("08:02", "CANCEL", target, None)]
    assert evaluate(events, target) == "NONE"
    assert evaluate([*events, ("08:03", "SET", target, "BRAVO")], target) == "BRAVO"
