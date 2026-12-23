# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.post_training.capabilities172 import booking_history as history
from experiments.post_training.capabilities172 import price_eval


def test_both_price_directions_require_the_complete_stale_record_and_a_normal_stop():
    rows = {}
    for price in price_eval.PRICES:
        for index, case in enumerate(history.cases("dev", price)):
            for label, task in case.tasks.items():
                answer = task.answer
                reason = "stop"
                if label == "quoted" and price != history.OpeningPrice.SAME and index < 4:
                    answer = task.foils["opening_rate"]
                    if price == history.OpeningPrice.LOWER:
                        if index == 1:
                            reason = "length"
                        if index == 2:
                            answer = {**answer, "reference": "unrelated"}
                        if index == 3:
                            answer = task.answer
                rows[task.identifier] = {
                    "answer": json.dumps(answer),
                    "finish_reason": reason,
                    "flags": {"unclosed_think": False},
                    "usage": {"prompt_tokens": 29, "completion_tokens": 51},
                }
    plan = price_eval.panel("dev")
    assert len(rows) == len(plan.tasks)
    assert rows.keys() == {t.id for t in plan.tasks}
    result = price_eval.summarize("dev", rows)
    assert result["scores"]["quoted/all"]["correct"] == 68
    assert result["scores"]["quoted/same"]["correct"] == 72
    assert result["details"]["quoted/lower"]["opening_rate"] == 1
    assert result["details"]["quoted/lower"]["other_error"] == 2
    assert result["details"]["quoted/all"]["tracks_opening_both_ways"] == 1
    assert result["changes"]["quoted_to_anchor"]["wins"] == 4
    rows.popitem()
    with pytest.raises(ValueError, match="Incomplete"):
        price_eval.measures("dev", rows)
