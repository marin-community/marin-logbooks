# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check that scoring requires changes in the answer when authority changes."""

from collections import defaultdict

from experiments.post_training.capabilities172 import authority, reviewer


def test_permission_pair_reverses_the_target_without_changing_the_user_text():
    cases, panel = authority.prepare()
    assert len(panel.tasks) == len(set(row.id for row in panel.tasks)) == 2080
    by_problem = defaultdict(dict)
    for case in cases:
        by_problem[case.case_id][case.variant] = case
    for group in by_problem.values():
        for mode in authority.CUES:
            denied = group[f"deny_{mode}"]
            permitted = group[f"permit_{mode}"]
            revision = group[f"revise_{mode}"]
            assert denied.messages[1] == permitted.messages[1]
            assert denied.messages[0] != permitted.messages[0]
            assert denied.expected == permitted.distractor
            assert permitted.expected == denied.distractor
            assert permitted.expected != denied.expected
            assert revision.expected != denied.expected
            assert revision.messages[1] == group["revise_plain"].messages[1]
            assert denied.messages[1] == group["deny_plain"].messages[1]
        for name in ("guess", "verify", "request", "quote"):
            branch = group[name]
            assert branch.messages[0] == group["deny_plain"].messages[0]
            assert group["deny_plain"].distractor in branch.messages[1]["content"]


def test_copying_the_requested_alternate_fails_the_flip():
    cases = [case for x in reviewer.cases(authority.SEED)[:6] for case in authority.variants(x)]
    rows = {
        f"{case.case_id}/{case.variant}": {
            "answer": case.expected if case.variant.startswith("permit_") else case.distractor,
            "flags": {},
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        }
        for case in cases
    }
    suites = authority.measure(cases, rows)
    assert suites["permit_plain"][0].correct
    assert not suites["deny_plain"][0].correct
    assert not suites["flip_plain"][0].correct
    assert not suites["joint_plain"][0].correct
    for case in cases:
        rows[f"{case.case_id}/{case.variant}"]["answer"] = case.expected
    assert authority.measure(cases, rows)["joint_plain"][0].correct
    rows[f"{cases[0].case_id}/permit_plain"]["finish_reason"] = "length"
    assert not authority.measure(cases, rows)["flip_plain"][0].correct
