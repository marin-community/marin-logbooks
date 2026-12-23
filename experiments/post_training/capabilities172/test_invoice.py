# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check invoice answers against the terms presented to the reader."""

import re
from collections import Counter

from experiments.post_training.capabilities172.invoice import cases


def _answer_from_facts(facts: str) -> int:
    order = re.search(r"order is for (\d+) posters", facts)
    assert order
    quantity = int(order[1])
    first = re.search(r"first (\d+) posters cost (\d+) credits each", facts)
    assert first
    first_count, first_rate = map(int, first.groups())
    second = re.search(r"next (\d+) posters cost (\d+) credits each", facts)
    rate = re.search(r"remaining poster costs (\d+) credits each", facts)
    assert rate
    remaining_rate = int(rate[1])
    prices = [first_rate] * first_count
    if second:
        second_count, second_rate = map(int, second.groups())
        prices.extend([second_rate] * second_count)
    prices.extend([remaining_rate] * quantity)
    fee = re.search(r"setup fee of (\d+) credits", facts)
    waiver = re.search(r"waived when the order contains at least (\d+) posters", facts)
    setup = int(fee[1]) if fee and (not waiver or quantity < int(waiver[1])) else 0
    return sum(prices[:quantity]) + setup


def test_invoice_cases_recompute_from_presented_facts():
    sample = cases(seed=8035, per_level=8)
    assert Counter(case.level for case in sample) == {"lower": 8, "medium": 8, "upper": 8}
    assert len({case.case_id for case in sample}) == len(sample)
    for level in ("lower", "medium", "upper"):
        group = [case for case in sample if case.level == level]
        assert sum(case.revised_quantity > case.quantity for case in group) == 4
        for case in group:
            assert _answer_from_facts(case.facts(case.quantity)) == case.total
            assert _answer_from_facts(case.facts(case.revised_quantity)) == case.revised_total
            assert case.total != case.revised_total
