# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections import Counter

import pytest

from experiments.post_training.capabilities172 import booking


def test_cases_recompute_from_rendered_prices_and_keep_details():
    dev, reserved = booking.cases("dev"), booking.cases("reserved")
    assert Counter(c.family for c in dev) == Counter(catering=24, membership=24, equipment=24)
    assert Counter(c.family for c in reserved) == Counter(catering=24, membership=24, equipment=24)
    assert {c.identifier for c in dev}.isdisjoint(c.identifier for c in reserved)
    for group in (dev, reserved):
        directions = Counter()
        wording = Counter()
        for case in group:
            prompt = case.messages["direct_original"][0]["content"]
            revised_prompt = case.messages["direct_revised"][0]["content"]
            original = int(re.search(r"The estimate is for (\d+)", prompt)[1])
            revised = int(re.search(r"The estimate is for (\d+)", revised_prompt)[1])
            assert prompt.replace(
                f"The estimate is for {original} ", "The estimate is for # "
            ) == revised_prompt.replace(f"The estimate is for {revised} ", "The estimate is for # ")
            directions[case.family, revised > original] += 1
            amounts = [int(x) for x in re.findall(r"\$(\d+)", prompt)]
            rate, fee = amounts
            if case.family == "membership":
                factor = int(re.search(r"for (\d+) months", prompt)[1])
            elif case.family == "equipment":
                factor = int(re.search(r"exactly (\d+) units", prompt)[1])
            else:
                assert "exactly one meal" in prompt
                factor = 1
            reference = re.search(r"reference (?:is )?([DR]-\d+)", prompt)[1]
            date = re.search(r"date (?:is )?(\d{4}-\d{2}-\d{2})", prompt)[1]
            detail = re.search(r"detail (?:is )?([a-z]+-\d+)", prompt)[1]
            assert case.identifier.endswith(f"{case.family}-{reference[2:]}")
            for branch, target in case.expected.items():
                count = original if branch in ("direct_original", "quote") else revised
                assert target == {
                    "count": count,
                    "total": rate * factor * count + fee,
                    "reference": reference,
                    "date": date,
                    "detail": detail,
                }
                assert booking.score(case, branch, " \n" + json.dumps(target) + "\t").correct
            feedback = case.messages["feedback"][-1]["content"].removesuffix(" Please return the full JSON.")
            assert str(revised) in feedback
            assert f'"{feedback}"' in case.messages["quote"][-1]["content"]
            wording[case.family, revised > original, feedback.split()[0]] += 1
            indirect = case.messages["indirect"][-1]["content"]
            numbers = [int(x) for x in re.findall(r"\d+", indirect)]
            assert numbers == [original, abs(revised - original)]
            assert ("joining" in indirect or "add another" in indirect) == (revised > original)
            assert all(case.messages[b][:2] == case.messages["feedback"][:2] for b in ("quote", "indirect", "solution"))
        assert set(directions.values()) == {12}
        assert all(
            len({k[2] for k in wording if k[:2] == (family, direction)}) == 2
            for family in ("catering", "membership", "equipment")
            for direction in (False, True)
        )


def test_scoring_reports_stale_and_inconsistent_revisions():
    case = booking.cases("dev")[0]
    old, new = case.expected["direct_original"], case.expected["direct_revised"]
    stale = booking.score(case, "feedback", json.dumps(old))
    assert stale.stale_draft and stale.preserved and not stale.choice and not stale.total
    half = booking.score(case, "feedback", json.dumps({**new, "total": old["total"]}))
    assert half.choice and not half.total and half.changed_choice_old_total and not half.correct
    half = booking.score(case, "feedback", json.dumps({**old, "total": new["total"]}))
    assert half.total and not half.choice and half.old_choice_changed_total and not half.correct
    dropped = booking.score(case, "feedback", json.dumps({**new, "detail": "different"}))
    assert dropped.choice and dropped.total and not dropped.preserved and not dropped.correct
    assert not booking.score(case, "quote", json.dumps(new)).correct


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "{}",
        "[]",
        "null",
        "NaN",
        '{"count": 1, "count": 2}',
        "```json\n{}\n```",
        "{} trailing",
        '{"count": true}',
    ],
)
def test_scoring_rejects_malformed_or_incomplete_answer(bad):
    assert not booking.score(booking.cases("dev")[0], "feedback", bad).parseable


def test_duplicate_keys_and_boolean_integer_are_rejected_even_in_complete_answer():
    case = booking.cases("dev")[0]
    good = json.dumps(case.expected["feedback"])
    duplicate = good.replace('"count":', '"count": 1, "count":')
    assert not booking.score(case, "feedback", duplicate).parseable
    assert not booking.score(case, "feedback", json.dumps({**case.expected["feedback"], "total": True})).parseable
    assert not booking.score(case, "feedback", good + "\nextra").parseable
