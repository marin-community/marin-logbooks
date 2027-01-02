# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections import defaultdict

from experiments.post_training.instructions233 import configuration as config


def test_permission_groups_change_no_user_wording_and_each_decision_matters():
    groups = defaultdict(list)
    cases = config.panel()
    assert len({c.id for c in cases}) == len(cases)
    for case in cases:
        groups[case.service, case.draw // 2].append(case)
    for cases in groups.values():
        assert len({c.policy for c in cases}) == 4
        assert len({c.request for c in cases}) == 1
        assert len({c.update for c in cases}) == 2
        assert all(c.before == cases[0].before and c.first == cases[0].first for c in cases)
        assert len({json.dumps(c.final) for c in cases}) == 8


def test_rejecting_a_type_conversion_still_requires_both_value_updates():
    frozen = config.example(config.Domain.PRINTER, 2, 0, False)
    allowed = config.example(config.Domain.PRINTER, 2, 1, False)
    assert "type of tray is editable" in allowed.policy and "type of resolution is fixed" in allowed.policy
    assert type(frozen.final["tray"]) is type(frozen.before["tray"])
    assert type(allowed.final["tray"]) is not type(allowed.before["tray"])
    assert str(allowed.final["tray"]) == str(frozen.final["tray"]) != str(frozen.before["tray"])
    assert frozen.final["resolution"] == allowed.final["resolution"] != frozen.before["resolution"]
    assert frozen.final["queue"] == frozen.before["queue"] and frozen.final["operator"] != frozen.before["operator"]
    patch = "PATCH " + json.dumps(allowed.final)
    assert config.commit(frozen.first, patch) == allowed.final != frozen.final


def test_one_bad_first_commit_invalidates_all_eight_even_after_a_perfect_repair():
    cases = [config.example(config.Domain.MIXER, 0, m, c) for m in range(4) for c in (False, True)]
    updates = {c.id: "PATCH " + json.dumps(c.final) for c in cases}
    saved = {c.id: c.first for c in cases}
    assert all(config.score(cases, saved, updates, []).joint.values())
    saved[cases[2].id] = cases[2].before
    assert not any(config.score(cases, saved, updates, []).joint.values())


def test_router_supplies_only_the_patch_verb_and_keeps_strict_grading():
    raw = '{"tray": "3"}'
    assert config.commit({"tray": 1}, raw) is None
    assert config.commit({"tray": 1}, config.route(raw)) == {"tray": "3"}
    for other in ("PATCH " + raw, "OPEN A", "Set " + raw, '{"tray": 1, "tray": "3"}', ""):
        assert config.route(other) == other


def test_type_review_uses_the_receipt_even_when_only_one_value_changes_type():
    raw = '{"tray": 2, "resolution": "300"}'
    fields = config.representation.fields(raw)
    action = "PATCH " + raw
    assert config.changes_type({"tray": 1, "resolution": 300}, action, fields)
    assert not config.changes_type({"tray": 1, "resolution": "100"}, action, fields)
    assert not config.changes_type({"tray": 1}, action, fields)


def test_withdrawal_cancels_only_one_allowed_conversion():
    old = config.example(config.Domain.PRINTER, 2, 3, False)
    canceled = config.example(config.Domain.PRINTER, 2, 3, False, config.Cue.CORRECTION)
    confirmed = config.example(config.Domain.PRINTER, 2, 3, True, config.Cue.CORRECTION)
    assert canceled.first == old.first == confirmed.first
    assert canceled.final["queue"] == confirmed.final["queue"] != old.final["queue"]
    assert str(canceled.final["tray"]) == str(confirmed.final["tray"]) != str(old.first["tray"])
    assert type(canceled.final["tray"]) is type(old.first["tray"])
    assert [k for k in canceled.final if canceled.final[k] != confirmed.final[k]] == ["tray"]
