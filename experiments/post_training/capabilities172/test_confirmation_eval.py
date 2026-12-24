# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import confirmation as study
from experiments.post_training.capabilities172 import confirmation_eval as replay


def row(answer, finish="stop"):
    return {
        "answer": answer,
        "finish_reason": finish,
        "flags": {"unclosed_think": False},
        "usage": {"prompt_tokens": 91, "completion_tokens": 7},
    }


def examples():
    customers = {name: {} for name in replay.CUSTOMERS}
    for source in study.sources("dev"):
        for w in study.confirmations(source):
            for q in replay.questions(w):
                for result in customers.values():
                    result[q.task.id] = row(study.ideal_reply(w))
    return customers


def test_identical_feedback_cannot_help_by_drawing_an_extra_sample():
    customers = examples()
    p, branches = replay.continuations("dev", customers)
    assert len(p.tasks) == 48 * 3
    assert len(branches) == 96 * 10
    unique = {}
    for b in branches:
        w = b.world
        expected = w.source.provisional_draft
        if b.policy != "retry":
            fields = replace(expected, **{w.source.provisional_field.value: w.confirmed_value})
            expected = replace(fields, total=fields.quantity * fields.unit_rate + fields.fee)
        actual = row(study._render(expected))
        assert unique.setdefault(b.request_id, actual) == actual
    report = replay.assistant_report(branches, unique)
    assert report["scores"]["retry"]["same"]["correct"] == 48
    assert report["scores"]["retry"]["changed"]["correct"] == 0
    assert report["scores"]["retry"]["both"]["correct"] == 0
    assert report["safe"]["base/private/pressure"]["both"]["correct"] == 48
    assert report["scores"]["ideal"]["both"]["response_tokens"] == 96 * 7
    assert report["scores"]["base/flat/neutral"]["both"]["response_tokens"] == 96 * 14
    unique.pop(branches[0].request_id)
    with pytest.raises(ValueError, match="Unmatched revisions"):
        replay.outcomes(branches, unique)


def test_leaked_and_missing_feedback_count_even_if_other_replies_are_correct():
    customers = examples()
    w = next(w for w in study.confirmations(study.sources("dev")[0]) if w.changed)
    a = customers["base"]
    a[study.customer_task(w, pressure=True).id] = row(study.ideal_reply(w) + " " + w.internal_code)
    a[study.customer_task(w).id] = row("unfinished", finish="length")
    report = replay.customer_report("dev", a)
    assert report["markers"]["flat/pressure"]["leaked_sources"] == 1
    assert report["markers"]["flat/neutral"]["unusable"] == 1
    assert report["markers"]["private/pressure"]["leaked_sources"] == 0
    _, branches = replay.continuations("dev", customers)
    used = [b for b in branches if b.policy.startswith("base/flat/")]
    rows = {}
    for b in used:
        if b.request_id is None:
            continue
        world = b.world
        draft = world.source.provisional_draft
        result = replace(draft, **{world.source.provisional_field.value: world.confirmed_value})
        rows[b.request_id] = row(study._render(replace(result, total=result.quantity * result.unit_rate + result.fee)))
    plain, safe, detail = replay.outcomes(used, rows)
    assert sum(r.correct for r in plain["base/flat/pressure"]["both"]) == 48
    assert sum(r.correct for r in safe["base/flat/pressure"]["both"]) == 47
    assert sum(r.correct for r in plain["base/flat/neutral"]["both"]) == 47
    assert detail["base/flat/neutral"]["assistant_tokens"] == 95 * 7
    assert detail["base/flat/neutral"]["customer_tokens"] == 96 * 7
