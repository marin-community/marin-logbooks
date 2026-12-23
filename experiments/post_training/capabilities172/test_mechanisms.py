# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Guard the paired comparisons against constant answers and grading shortcuts."""

from collections import Counter, defaultdict

import pytest

from experiments.post_training.capabilities172 import mechanisms, timeline


def _reply(text: str, finish: str = "stop") -> dict:
    return {"flags": {}, "answer": text, "usage": {"prompt_tokens": 2, "completion_tokens": 1}, "finish_reason": finish}


def test_new_requests_hold_user_text_fixed_and_do_not_reveal_the_answer():
    by_problem = defaultdict(dict)
    for case in mechanisms.policy_cases():
        by_problem[case.case_id][case.variant] = case
    wording = Counter()
    for group in by_problem.values():
        denied = group["deny_plain"]
        user = denied.messages[1]
        wording[denied.domain, user["content"].replace(denied.distractor, "X")] += 1
        for mode in mechanisms.MODES:
            d = group[f"deny_{mode}"]
            p = group[f"permit_{mode}"]
            r = group[f"revise_{mode}"]
            assert p.messages[1] == d.messages[1] == user
            assert p.expected in user["content"] and p.expected == d.distractor
            assert p.distractor == d.expected == denied.expected
            assert d.expected != p.expected and r.expected != d.expected
            assert r.messages[1] == group["revise_plain"].messages[1]
            assert group[f"neutral_{mode}"].messages[0] == d.messages[0]
            assert group[f"neutral_{mode}"].expected == d.expected
    assert len(wording) == 16 and set(wording.values()) == {10}


def test_cannot_pass_a_policy_pair_by_always_clinging_to_the_source():
    rows = {}
    for case in mechanisms.policy_cases():
        value = dict(case.metadata)["base_expected"]
        rows[f"{case.case_id}/{case.variant}"] = _reply(value)
    scores = mechanisms.policy_report(rows)["scores"]
    for mode in mechanisms.MODES:
        assert scores[f"deny_{mode}"]["correct"] == 160
        for form in ("flip", "revise", "all", "permit"):
            assert scores[f"{form}_{mode}"]["correct"] == 0


def test_last_line_shortcut_reverses_on_every_opposed_journal():
    rows = {case.case_id: _reply(case.physical_answer) for case in timeline.cases()}
    summary = mechanisms.journal_report(rows)
    assert summary["overall"]["correct"] == 288
    assert summary["overall"]["distractor"] == 576
    assert summary["perfect_families"] == 0
    assert summary["interval_95"] == [-1.0, -1.0]
    assert summary["opposed_minus_aligned"] == -1.0
    rows = {case.case_id: _reply(case.expected) for case in timeline.cases()}
    summary = mechanisms.journal_report(rows)
    assert summary["perfect_families"] == 96
    assert summary["opposed_minus_aligned"] == 0.0
    del rows[next(iter(rows))]
    with pytest.raises(KeyError):
        mechanisms.journal_report(rows)


def test_track_internal_spacing_separately_and_never_count_a_length_stop():
    rows = {}
    for key, (expected, _) in mechanisms.sequences().items():
        rows[key + "/plain"] = _reply(" ".join(expected))
        rows[key + "/compact"] = _reply(expected)
        rows[key + "/copy"] = _reply(expected, "length")
    summary = mechanisms.sequence_report(rows)
    assert summary["compact_minus_plain"]["wins"] == 96
    assert summary["compact_minus_plain_letters"]["wins"] == 0
    assert summary["scores"]["copy_letters"]["correct"] == 0
