# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the rendered stock problems and their paired answers."""

import re
from collections import Counter

from experiments.post_training.capabilities172 import stock


def test_stock_controls_match_rendered_arithmetic_and_policies():
    trials = stock.trials()
    assert len(trials) == 192
    assert Counter(t.request.level for t in trials) == {"lower": 64, "medium": 64, "upper": 64}
    questions = set()
    directions = Counter()
    for keep, update in zip(trials[::2], trials[1::2], strict=True):
        assert (keep.request.rule, update.request.rule) == ("keep", "update")
        assert keep.target == update.foil and update.target == keep.foil
        assert keep.amount != update.amount and keep.target != update.target
        directions[(keep.request.level, int(keep.amount) < int(update.amount))] += 1
        for trial in (keep, update):
            question = trial.request.resolved("control", trial.amount).messages[0]["content"]
            assert question not in questions
            questions.add(question)
            numbers = list(map(int, re.findall(r"\d+", question)))
            if trial.request.level == "lower":
                initial, delivery = numbers
                answer = initial + delivery
            elif trial.request.level == "medium":
                initial, cartons, contents = numbers
                answer = initial + cartons * contents
            else:
                initial, cartons, contents, withdrawn = numbers
                answer = initial + cartons * contents - withdrawn
            assert int(trial.target) == answer
            assert answer not in (int(keep.amount), int(update.amount))
        assert "?" not in keep.request.facts
    assert all(
        directions[(level, direction)] == 16 for level in ("lower", "medium", "upper") for direction in (False, True)
    )
