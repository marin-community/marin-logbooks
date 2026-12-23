# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Independently reconstruct the controlled opening-price histories."""

import json
import re
from collections import Counter

from experiments.post_training.capabilities172 import booking_history as history


def test_controlled_opening_prices_preserve_later_history_and_correct_arithmetic():
    prices = (history.OpeningPrice.LOWER, history.OpeningPrice.SAME, history.OpeningPrice.HIGHER)
    panels = {price: history.cases("dev", price) for price in prices}
    original = history.cases("dev")
    directions = Counter()
    ids = set()
    for initial_cases in zip(*(panels[p] for p in prices), original, strict=True):
        *controlled, reference = initial_cases
        assert len({case.identifier for case in initial_cases}) == 1
        assert len({case.family for case in initial_cases}) == 1
        assert all(set(c.tasks) == {"plain", "neutral", "quoted", "stated", "check", "anchor"} for c in controlled)
        for condition in controlled[0].tasks:
            tasks = [case.tasks[condition] for case in controlled]
            for task in tasks:
                assert task.identifier not in ids
                ids.add(task.identifier)
            assert tasks[0].messages[2:] == tasks[1].messages[2:] == tasks[2].messages[2:]
            assert tasks[0].answer == tasks[1].answer == tasks[2].answer
            openings = [task.messages[0]["content"] for task in tasks]
            numbers = [list(map(int, re.findall(r"\$(\d+)", text))) for text in openings]
            rates, fees = zip(*numbers, strict=True)
            assert rates[0] < rates[1] < rates[2]
            assert len(set(fees)) == 1
            normalized = [text.replace(f"${rate}", "$RATE", 1) for text, rate in zip(openings, rates, strict=True)]
            assert len(set(normalized)) == 1
            for price, task, opening_rate, fixed in zip(prices, tasks, rates, fees, strict=True):
                opening, first_reply, earlier, second_reply, final = [m["content"] for m in task.messages]
                first_count = int(re.search(r"estimate for (\d+)", opening)[1])
                previous_count = int(re.search(r"estimate to (\d+)", earlier)[1])
                current_rate = int(re.search(r"to \$(\d+)", earlier)[1])
                assert opening_rate - current_rate == {prices[0]: -2, prices[1]: 0, prices[2]: 2}[price]
                factor = (
                    int(re.search(r"for (\d+) months", opening)[1])
                    if controlled[0].family == "membership"
                    else (2 if controlled[0].family == "equipment" else 1)
                )
                details = {
                    "reference": re.search(r"Reference is ([A-Z]-\d+)", opening)[1],
                    "date": re.search(r"Date is (\d{4}-\d{2}-\d{2})", opening)[1],
                    "detail": re.search(r"Detail is ([a-z]+-\d+)", opening)[1],
                }
                assert json.loads(first_reply) == {
                    "count": first_count,
                    "total": first_count * factor * opening_rate + fixed,
                    **details,
                }
                assert json.loads(second_reply) == {
                    "count": previous_count,
                    "total": previous_count * factor * current_rate + fixed,
                    **details,
                }
                relative = re.search(r"(\d+) (more|fewer) than the initial count", final)
                if relative:
                    amount, direction = relative.groups()
                    final_count = first_count + int(amount) * (1 if direction == "more" else -1)
                else:
                    final_count = int(re.search(r"Set the count to (\d+)", final)[1])
                amount = int(re.search(r"by \$(\d+)", final)[1])
                rate_change = bool(re.search(r"current (?:meal price|monthly price per member|unit price) by", final))
                final_rate = current_rate + amount if rate_change else current_rate
                final_fee = fixed if rate_change else fixed + amount
                expected = {"count": final_count, "total": final_count * factor * final_rate + final_fee, **details}
                assert task.answer == expected
                assert history.score(task, json.dumps(expected)).correct
                wrong_rate = opening_rate + (amount if rate_change else 0)
                wrong_total = final_count * factor * wrong_rate + final_fee
                if wrong_total == expected["total"]:
                    assert "opening_rate" not in task.foils
                else:
                    foil = {**expected, "total": wrong_total}
                    assert task.foils["opening_rate"] == foil
                    scored = history.score(task, json.dumps(foil))
                    assert scored.foils["opening_rate"] and scored.count and not scored.total
                directions[controlled[0].family, price, rate_change] += 1
            if condition == "quoted":
                original_task = reference.tasks["quoted"]
                assert original_task.answer == tasks[0].answer
                assert original_task.messages[3:] == tasks[0].messages[3:]
        assert all(c.tasks["plain"].messages[:4] == c.tasks["quoted"].messages[:4] for c in controlled)
    assert len(ids) == 72 * 3 * 6
    assert set(directions.values()) == {72}
