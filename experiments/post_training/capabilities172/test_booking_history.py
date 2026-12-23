# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections import Counter

import pytest

from experiments.post_training.capabilities172 import booking_history as history


def test_rendered_histories_and_controls_have_correct_independent_answers():
    dev, reserved = history.cases("dev"), history.cases("reserved")
    assert {c.identifier for c in dev}.isdisjoint(c.identifier for c in reserved)
    for group in (dev, reserved):
        assert Counter(c.family for c in group) == Counter(catering=24, membership=24, equipment=24)
        ids = set()
        for case in group:
            assert len(case.tasks) == 9
            for task in case.tasks.values():
                assert task.identifier not in ids
                ids.add(task.identifier)
            messages = case.tasks["both"].messages
            opening, earlier, final = messages[0]["content"], messages[2]["content"], messages[4]["content"]
            initial_count = int(re.search(r"estimate for (\d+)", opening)[1])
            previous_count = int(re.search(r"estimate to (\d+)", earlier)[1])
            initial_rate, fee = map(int, re.findall(r"\$(\d+)", opening))
            previous_rate = int(re.search(r"to \$(\d+)", earlier)[1]) if "$" in earlier else initial_rate
            offset, direction = re.search(r"(\d+) (more|fewer) than the initial count", final).groups()
            final_count = initial_count + int(offset) * (1 if direction == "more" else -1)
            adjustment = int(re.search(r"by \$(\d+)", final)[1])
            rate_changed = (
                "current meal price" in final or "current monthly price" in final or "current unit price" in final
            )
            final_rate = previous_rate + adjustment if rate_changed else previous_rate
            final_fee = fee if rate_changed else fee + adjustment
            factor = (
                int(re.search(r"for (\d+) months", opening)[1])
                if case.family == "membership"
                else (2 if case.family == "equipment" else 1)
            )
            reference = re.search(r"Reference is ([A-Z]-\d+)", opening)[1]
            date = re.search(r"Date is (\d{4}-\d{2}-\d{2})", opening)[1]
            detail = re.search(r"Detail is ([a-z]+-\d+)", opening)[1]
            states = {
                "count": (final_count, previous_rate, fee),
                "price": (previous_count, final_rate, final_fee),
                "both": (final_count, final_rate, final_fee),
            }
            assert final_count not in (previous_count, initial_count)
            assert previous_count + final_count - initial_count != final_count
            assert case.tasks["both"].foils["previous_as_initial"]["count"] == (
                previous_count + final_count - initial_count
            )
            for mode, (count, rate, fixed) in states.items():
                expected = {
                    "count": count,
                    "total": count * factor * rate + fixed,
                    "reference": reference,
                    "date": date,
                    "detail": detail,
                }
                for variant in (mode, f"fresh_{mode}"):
                    task = case.tasks[variant]
                    assert task.answer == expected
                    assert history.score(task, json.dumps(expected)).correct
                fresh = case.tasks[f"fresh_{mode}"].messages[0]["content"]
                assert int(re.search(r"estimate for (\d+)", fresh)[1]) == count
                assert list(map(int, re.findall(r"\$(\d+)", fresh))) == [rate, fixed]
            for variant in ("quoted", "explicit", "supplied"):
                assert case.tasks[variant].answer == case.tasks["both"].answer
            assert json.loads(messages[1]["content"])["total"] == initial_count * factor * initial_rate + fee
            assert json.loads(messages[3]["content"])["total"] == previous_count * factor * previous_rate + fee
            quote = case.tasks["quoted"].messages[-1]["content"]
            assert "obsolete" in quote and str(previous_count) in quote and final in quote


def test_scoring_distinguishes_stale_partial_and_malformed_answers():
    task = history.cases("dev")[0].tasks["both"]
    assert history.score(task, json.dumps(task.answer)).correct
    stale = history.score(task, json.dumps(task.foils["previous"]))
    assert stale.foils["previous"] and not stale.correct
    wrong_base = history.score(task, json.dumps(task.foils["previous_as_initial"]))
    assert wrong_base.foils["previous_as_initial"] and not wrong_base.correct
    old_price = history.score(task, json.dumps(task.foils["previous_price"]))
    assert old_price.count and not old_price.total and not old_price.correct
    broken = {**task.answer, "detail": "wrong"}
    assert not history.score(task, json.dumps(broken)).preserved
    good = json.dumps(task.answer)
    for invalid in (
        good + " extra",
        good.replace('"count":', '"count": 1, "count":'),
        json.dumps({**task.answer, "total": True}),
        "```json\n" + good + "\n```",
    ):
        assert not history.score(task, invalid).parseable


@pytest.mark.parametrize("split", ["dev", "reserved"])
def test_split_balances_rendered_history_factors(split):
    counts = Counter()
    previous_deltas = {family: set() for family in ("catering", "membership", "equipment")}
    for case in history.cases(split):
        task = case.tasks["both"]
        opening, earlier, final = task.messages[0]["content"], task.messages[2]["content"], task.messages[-1]["content"]
        first = int(re.search(r"estimate for (\d+)", opening)[1])
        previous = int(re.search(r"estimate to (\d+)", earlier)[1])
        previous_deltas[case.family].add(previous - first)
        direction = "more" if " more than the initial count" in final else "fewer"
        price_type = "fee" if "fee by" in final else "rate"
        counts[case.family, direction, "$" in earlier, price_type] += 1
    assert len(counts) == 24
    assert set(counts.values()) == {3}
    assert all(deltas == {-6, -3, 3, 6} for deltas in previous_deltas.values())
