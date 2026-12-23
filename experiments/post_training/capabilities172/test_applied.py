# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct totals from the exact text shown to the policy."""

import re

from experiments.post_training.capabilities172 import applied


def _shifts(text: str) -> tuple[int, tuple]:
    schedule = text.split("lengths in hours are ")[1].split(", in order")[0]
    hours = [int(s) for s in schedule.split(", ")]
    closed, lost = map(int, re.findall(r"Shift (\d+) loses (\d+)", text)[0])
    special = [int(s) for s in re.findall(r"During shift (\d+) alone", text)]
    rate = int(text.split("rate is ")[1].split()[0])
    units = 0
    production = []
    for i, count in enumerate(hours, 1):
        remaining = count
        if i == closed:
            remaining -= lost
        if i == 1 and "spent on setup" in text:
            remaining -= 1
        assert remaining >= 0
        production.append((rate + int(i in special), remaining))
        for _ in range(remaining):
            units += rate
            if i in special:
                units += 1
    return units, tuple(sorted(production))


def _batches(text: str) -> tuple[int, tuple]:
    size = int(text.split(" of ")[-1].split()[0])
    reserve = int(text.split("Reserve ")[1].split()[0])
    packed = 0
    usable = []
    for bin_id, items, damaged in re.findall(r"Bin (\d+) holds (\d+) \w+, including (\d+)", text):
        count = int(items) - int(damaged)
        if bin_id == "1":
            count -= reserve
        assert count >= 0
        usable.append(count)
        while count >= size:
            packed += 1
            count -= size
    return packed, (size, tuple(sorted(usable)))


def _inventory(text: str) -> tuple[int, tuple]:
    start = int(text.split("starts with ")[1].split()[0])
    stock = start
    n = 0
    days = []
    for line in text.splitlines()[1:-1]:
        day, demand, pack, cap = map(int, re.findall(r"\d+", line))
        assert day == len(days) + 1
        days.append((demand, pack, cap))
        while stock < demand:
            stock += pack
            n += 1
        stock -= demand
        if stock > cap:
            stock = cap
    return n, (start, *days[:-1], days[-1][:2])


def test_applied_answers_from_rendered_questions():
    solvers = {"shifts": _shifts, "batches": _batches, "inventory": _inventory}
    problems = applied.cases("dev") + applied.cases("heldout")
    seen = set()
    assert len({case.case_id for case in problems}) == 432
    for case in problems:
        result, key = solvers[case.family](case.question)
        assert result == case.answer, case
        assert (case.family, key) not in seen
        seen.add((case.family, key))
