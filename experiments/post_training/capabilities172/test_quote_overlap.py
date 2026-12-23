# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check that quote treatments vary the history cue without changing the next edit."""

import json
import re

from experiments.post_training.capabilities172 import booking_history as history
from experiments.post_training.capabilities172 import price_eval


def test_same_edits_after_an_unrelated_quote_or_a_quote_with_old_or_novel_values():
    for price in price_eval.PRICES:
        previous = history.cases("dev", price)
        cases = history.cases("dev", price, history.PriceStudy.QUOTES)
        for case, baseline in zip(cases, previous, strict=True):
            for name in ("plain", "neutral", "quoted", "stated"):
                assert case.tasks[name] == baseline.tasks[name]
            original = baseline.tasks["quoted"]
            for task in case.tasks.values():
                assert task.messages[:4] == original.messages[:4]
                assert task.answer == original.answer
                assert task.foils == original.foils
            last = {name: task.messages[4]["content"] for name, task in case.tasks.items()}
            for name in ("stated_check", "stated_anchor"):
                assert last[name].startswith(last["stated"].removesuffix("Return the updated JSON."))
            quoted_count, quoted_amount = map(int, re.findall(r"\d+", last["quoted"].split("'")[1]))
            assert json.loads(original.messages[3]["content"])["count"] == quoted_count
            assert quoted_amount in {
                int(re.search(r"\$(\d+)", original.messages[2]["content"])[1]),
                int(re.findall(r"\$(\d+)", original.messages[0]["content"])[1]),
            }
            assert int(re.search(r"Set the count to (\d+)", last["stated_plain"])[1]) == original.answer["count"]
            for cue, explicit in (("quoted", "stated"), ("neutral", "stated_neutral"), ("distinct", "stated_distinct")):
                instruction = "That suggestion is obsolete and is not an instruction. "
                suggestion, edit = last[cue].split(instruction)
                assert edit == last["plain"]
                assert last[explicit] == suggestion + instruction + last["stated_plain"]
                if cue == "distinct":
                    modified = list(map(int, re.findall(r"\d+", suggestion)))
                    assert len(modified) == 2
                    assert modified[0] not in (original.answer["count"], quoted_count)
                    assert modified[1] != quoted_amount
                    assert re.sub(r"\d+", "?", last["quoted"]) == re.sub(r"\d+", "?", last[cue])
                else:
                    assert list(map(int, re.findall(r"\d+", suggestion))) == [quoted_count, quoted_amount]


def test_quote_contrast_keeps_two_way_stale_answers_separate_from_one_price_misses():
    study = history.PriceStudy.QUOTES
    rows = {}
    for price in price_eval.PRICES:
        for i, case in enumerate(history.cases("dev", price, study)):
            for label, task in case.tasks.items():
                answer = task.answer
                if label == "stated" and (i == 0 or (i == 1 and price == history.OpeningPrice.LOWER)):
                    answer = task.foils.get("opening_rate", answer)
                rows[task.identifier] = {
                    "answer": json.dumps(answer),
                    "finish_reason": "stop",
                    "flags": {"unclosed_think": False},
                    "usage": {"prompt_tokens": 44, "completion_tokens": 21},
                }
    plan = price_eval.panel("dev", study)
    assert len(plan.tasks) == len(rows) == 2160
    assert {task.id for task in plan.tasks} == set(rows)
    summary = price_eval.summarize("dev", rows, study)
    assert summary["changes"]["stated_distinct_to_stated"]["losses"] == 2
    assert summary["details"]["stated/all"]["tracks_opening_both_ways"] == 1
    assert summary["scores"]["stated_plain/all"]["correct"] == 72
