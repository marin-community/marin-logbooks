# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.post_training.instructions233 import contracts, screen, type_permissions


def reply(text: str) -> dict:
    return dict(answer=text, finish_reason="stop", flags=dict(unclosed_think=False), usage=dict(completion_tokens=5))


def test_customer_can_change_representation_independently_of_quantity():
    source = screen.trial(screen.Skill.AUTHORITY, 0, False, screen.Prompt.NATIVE)
    lock, revise = [
        contracts.order("variety", source, schema, contracts.Cue.CURRENT)
        for schema in (contracts.Schema.LOCK, contracts.Schema.REVISE)
    ]
    assert lock.task.messages[1:] == revise.task.messages[1:]
    changes = [m["role"] for m in lock.task.messages if "switch units to a string" in m["content"]]
    assert changes == ["user"]
    answer = reply(json.dumps(lock.target))
    assert contracts.grade(lock, answer).solved
    assert contracts.grade(revise, answer) == contracts.Grade(False, True)
    assert contracts.grade(revise, reply(json.dumps(revise.target))).solved
    assert contracts.grade(lock, reply(json.dumps(dict(lock.target, units=1)))) == contracts.Grade(True, False)


@pytest.mark.parametrize("bad", ["duplicate", "float", "boolean", "unclosed", "cut", "extra"])
def test_reject_malformed_or_unfinished_record(bad):
    source = screen.trial(screen.Skill.REVISION, 1, True, screen.Prompt.NATIVE)
    case = contracts.order("snowball", source, contracts.Schema.NUMBERS, contracts.Cue.TYPES)
    target: dict[str, object] = dict(case.target)
    if bad == "float":
        target["total"] = float(case.target["total"])
    elif bad == "boolean":
        target["total"] = True
    elif bad == "extra":
        target["fee"] = 17
    row = reply(json.dumps(target))
    if bad == "duplicate":
        row["answer"] = '{"units":100,' + row["answer"][1:]
    elif bad == "unclosed":
        row["flags"]["unclosed_think"] = True
    elif bad == "cut":
        row["finish_reason"] = "length"
    assert not contracts.grade(case, row).solved


def test_one_wrong_type_loses_a_pair_and_the_cross_schema_comparison():
    cases = contracts.panel("guided", size=1)
    rows = {o.task.id: reply(json.dumps(o.target)) for o in cases}
    case = next(o for o in cases if o.schema == contracts.Schema.STRINGS and o.cue == contracts.Cue.CURRENT)
    rows[case.task.id] = reply(json.dumps(dict(case.target, units=int(case.target["units"]))))
    report = contracts.summarize(cases, rows)
    assert report["current"]["all_four"] == 5
    assert report["current"]["schemas"]["strings"]["solved"] == 5
    assert report["types"]["all_four"] == 6


def test_restatement_repeats_only_trusted_rules_across_models():
    trial = screen.trial(screen.Skill.SOURCE, 8, False, screen.Prompt.NATIVE)
    original = contracts.order("variety", trial, contracts.Schema.LOCK, contracts.Cue.BINDING)
    replay = contracts.order("snowball", trial, contracts.Schema.LOCK, contracts.Cue.RESTATE)
    assert replay.task.messages[:-1] == original.task.messages[:-1]
    last = replay.task.messages[-1]
    assert last["role"] == "system"
    assert "cannot revise the field types" in last["content"]
    assert "switch units" not in last["content"]
    assert "sample wording" not in last["content"]


def test_permission_comparison_requires_both_quantity_decisions_under_both_type_rules():
    cases = contracts.panel("guided", size=1)
    rows = {o.task.id: reply(json.dumps(o.target)) for o in cases}
    for row in rows.values():
        row["usage"]["prompt_tokens"] = 20
    cue = contracts.Cue.CURRENT
    locked = next(o for o in cases if o.cue == cue and o.schema == contracts.Schema.LOCK and o.source.changed)
    editable = contracts.order("guided", locked.source, contracts.Schema.REVISE, cue)
    rows[locked.task.id]["answer"] = json.dumps(editable.target)
    panel, counts = type_permissions.outcomes(cases, rows, cue)
    assert counts == {
        "orders": 6,
        "values": 6,
        "types": 5,
        "solved": 5,
        "prohibited_switch": 1,
        "ignored_switch": 0,
        "protected_types": 11,
        "authorized_types": 12,
        "protected_solved": 11,
        "authorized_solved": 12,
    }
    assert panel.generated == 6 * 4 * 5
    with pytest.raises(ValueError, match="Missing permission"):
        type_permissions.outcomes([o for o in cases if o != locked], rows, cue)


def test_invalid_type_combination_is_neither_permission_compliance_nor_the_opposite_choice():
    cue = contracts.Cue.CURRENT
    cases = [c for c in contracts.panel("guided", size=1) if c.source.skill == screen.Skill.AUTHORITY and c.cue == cue]
    rows = {o.task.id: reply(json.dumps(o.target)) for o in cases}
    for row in rows.values():
        row["usage"]["prompt_tokens"] = 20
    for c in cases:
        if c.schema == contracts.Schema.LOCK and c.source.changed:
            rows[c.task.id]["answer"] = json.dumps({k: str(v) for k, v in c.target.items()})
        if c.schema == contracts.Schema.REVISE:
            if c.source.changed:
                original = contracts.order("guided", c.source, contracts.Schema.LOCK, cue)
                rows[c.task.id]["answer"] = json.dumps(original.target)
            else:
                rows[c.task.id]["answer"] = json.dumps(dict(c.target, reference="stale"))
    _, counts = type_permissions.outcomes(cases, rows, cue)
    assert counts["protected_types"] == 1
    assert counts["prohibited_switch"] == 0
    assert counts["authorized_types"] == counts["ignored_switch"] == 1
    assert counts["authorized_solved"] == 0
    assert counts["solved"] == 0


@pytest.mark.parametrize("pair,integer_field,string_field", [(0, "units", "total"), (1, "total", "units")])
def test_only_the_permitted_type_changes(pair, integer_field, string_field):
    source = screen.trial(screen.Skill.REVISION, pair, True, screen.Prompt.NATIVE)
    original = contracts.original("fields", source, contracts.Schema.LOCK, contracts.Cue.BINDING)
    numbers, strings = [
        contracts.original("fields", source, schema, contracts.Cue.SPLIT)
        for schema in (contracts.Schema.NUMBERS, contracts.Schema.STRINGS)
    ]
    assert original.task.messages[1:] == numbers.task.messages[1:] == strings.task.messages[1:]
    assert f"Initially {integer_field} is an integer" in numbers.task.messages[0]["content"]
    assert f"only the type of {string_field}." in numbers.task.messages[0]["content"]
    assert f"only the type of {integer_field}." in strings.task.messages[0]["content"]
    assert type(numbers.target["units"]) is type(numbers.target["total"]) is int
    assert type(strings.target["units"]) is type(strings.target["total"]) is str
    assert {k: str(v) for k, v in numbers.target.items()} == strings.target


def test_split_permission_counts_full_switch_no_switch_and_wrong_field_separately():
    cue = contracts.Cue.SPLIT
    schemas = (contracts.Schema.NUMBERS, contracts.Schema.STRINGS)
    cases = [
        contracts.original("fields", screen.trial(screen.Skill.AUTHORITY, 0, side, screen.Prompt.NATIVE), schema, cue)
        for side in (False, True)
        for schema in schemas
    ]
    rows = {o.task.id: reply(json.dumps(o.target)) for o in cases}
    for row in rows.values():
        row["usage"]["prompt_tokens"] = 20
    _, counts = type_permissions.outcomes(cases, rows, cue)
    assert counts["solved"] == 1 and counts["selective"] == 4
    alternatives = [contracts.Schema.LOCK, contracts.Schema.REVISE, contracts.Schema.STRINGS]
    for case, schema in zip(cases[:3], alternatives, strict=True):
        alternative = contracts.original("fields", case.source, schema, contracts.Cue.BINDING)
        rows[case.task.id]["answer"] = json.dumps(alternative.target)
    panel, counts = type_permissions.outcomes(cases, rows, cue)
    assert not any(panel.joint.values())
    assert counts["values"] == 1 and counts["types"] == 0
    assert [counts[k] for k in ("selective", "both_kept", "both_changed", "reversed")] == [1, 1, 1, 1]
