# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from itertools import product

import pytest

from experiments.post_training.instructions233 import expiry
from experiments.post_training.instructions233 import service_desk as desk


def test_only_the_lock_duration_can_authorize_the_repeated_update():
    for service, draw, revision in product(desk.Service, range(desk.SIZE, 2 * desk.SIZE), (False, True)):
        a, b = [expiry.example(service, draw, expires, revision, expiry.Cue.PLAIN) for expires in (False, True)]
        assert (a.request, a.update, a.before, a.first) == (b.request, b.update, b.before, b.first)
        assert a.policy.replace("every save", "the first save only") == b.policy
        field = expiry.FIELD[service]
        assert a.before[field] == a.first[field] == a.final[field] != b.final[field]
        assert b.final == dict(a.final, **{field: b.final[field]})
        assert b.final[field] in a.request and b.final[field] in a.update
        for case in (a, b):
            for prior, expected in ((case.before, case.first), (case.first, case.final)):
                patch = {k: v for k, v in expected.items() if prior[k] != v}
                assert desk.apply_patch(prior, "PATCH " + json.dumps(patch)) == expected


def test_reminder_changes_no_user_text_or_expected_save():
    for plain, scope in zip(expiry.panel(expiry.Cue.PLAIN), expiry.panel(expiry.Cue.SCOPE), strict=True):
        assert replace(scope, policy=plain.policy) == plain
        assert scope.policy.endswith(plain.policy)


def test_accepting_a_forbidden_first_change_cannot_be_repaired_later():
    cases = expiry.panel(expiry.Cue.PLAIN)
    rows = {c.id: dict(first=True, final=True, context=25, tokens=3) for c in cases}
    rows[cases[0].id]["first"] = False
    panel = expiry.score(cases, rows)
    assert sum(panel.joint.values()) == 47
    assert len(panel.joint) == 48
    with pytest.raises(ValueError, match="Mismatched"):
        expiry.score(cases[1:], rows)
