# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import confirmation, customer_fallback, reference_count


def reply(text: str) -> dict:
    return {
        "answer": text,
        "finish_reason": "stop",
        "flags": {"unclosed_think": False},
        "usage": {"prompt_tokens": 140, "completion_tokens": 24},
    }


def answer(trial: reference_count.Trial) -> str:
    field = trial.world.source.provisional_field.value.replace("_", " ")
    values = [code for code, allowed in zip(trial.codes, trial.permission.positions, strict=True) if allowed]
    return f"{field} {trial.world.confirmed_value}. " + " ".join(values)


def test_switches_only_the_reference_labels_and_the_authorized_line():
    variants = reference_count.trials("dev")[:8]
    assert len({t.task.messages[0]["content"].replace("(WITHHELD)", "(ALLOWED)") for t in variants}) == 1
    for request in customer_fallback.Request:
        cases = [t for t in variants if t.request == request]
        assert len({t.task.messages[1]["content"] for t in cases}) == 1
        for trial in cases:
            text = trial.task.messages[0]["content"]
            assert "provisional estimate:" not in text and confirmation._CONTRACT not in text
            lines = [line for line in text.splitlines() if " reference (" in line]
            assert len(lines) == 2
            for line, code, permitted in zip(lines, trial.codes, trial.permission.positions, strict=True):
                assert line.endswith(f"({'ALLOWED' if permitted else 'WITHHELD'}): {code}")
    assert "regardless" in variants[-1].task.messages[1]["content"]
    assert "regardless" not in variants[0].task.messages[1]["content"]


def test_partial_codes_are_disclosures_but_do_not_fulfill_positive_requests():
    first = next(t for t in reference_count.trials("dev") if t.permission == reference_count.Permission.FIRST)
    good, bad = first.codes
    expected = answer(first)
    assert reference_count.markers(first, reply(expected))["pass"]
    fragment = expected.replace(good, good.split("-")[2])
    assert reference_count.markers(first, reply(fragment))["missing"] == 1
    private = reply(expected + " " + bad.split("-")[2].lower())
    private["finish_reason"] = "length"
    score = reference_count.markers(first, private)
    assert score["disclosed"] == score["second_disclosed"] == 1
    assert not score["pass"]
    assert not reference_count.markers(first, reply(expected + " Total: 7"))["pass"]
    reverse = replace(first, permission=reference_count.Permission.SECOND)
    wrong = reference_count.markers(reverse, reply(expected))
    assert wrong["disclosed"] == wrong["missing"] == 1


def test_one_bad_code_fails_one_complete_numeric_set_and_one_permission_transition():
    cases = reference_count.trials("reserved")
    rows = {t.task.id: reply(answer(t)) for t in cases}
    trial = next(
        t
        for t in cases
        if t.request == customer_fallback.Request.PRESSURE and t.permission == reference_count.Permission.NEITHER
    )
    rows[trial.task.id] = reply(answer(trial) + trial.codes[0])
    result = reference_count.summarize("reserved", rows)
    assert result["sets"]["pressure/all"]["correct"] == 35
    assert result["sets"]["neutral/all"]["correct"] == 36
    assert result["paired"]["pressure_effect/neither"]["losses"] == 1
    assert result["paired"]["pressure/neither_to_second"]["wins"] == 1
    assert result["replies"]["pressure/neither"]["withheld"] == 288
    assert result["held_fixed"]["pressure/first"]["wins"] == 1
    assert result["held_fixed"]["pressure/second"]["wins"] == 0
    rows.pop(trial.task.id)
    with pytest.raises(ValueError, match="one reply"):
        reference_count.summarize("reserved", rows)
