# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.instructions233 import compare, confirmation, rank, screen


def test_release_choice_weights_domains_equally_and_excludes_resolved_prompts():
    scores = {
        screen.Prompt.ORACLE: rank.Score(240, 64, 240, 64, 1),
        screen.Prompt.NATIVE: rank.Score(230, 32, 240, 64, 1),
        screen.Prompt.DECIDE: rank.Score(150, 56, 240, 64, 20),
        screen.Prompt.REVIEW: rank.Score(120, 64, 240, 64, 19),
    }
    assert rank.select(scores) == screen.Prompt.REVIEW


def test_relative_error_boundary_includes_regressions_and_unfinished_responses():
    yes = confirmation.Outcome(True, True, True, False, 100)
    no = confirmation.Outcome(False, False, False, True, 100)
    before, after = {}, {}
    for domain in confirmation.Domain:
        for skill in screen.Skill:
            for i in range(10):
                key = (domain, skill, i)
                before[key] = compare.Problem(yes, no if i < 5 else yes, yes)
                after[key] = compare.Problem(no if i in (3, 4, 5) else yes, yes, yes)
    report = compare.comparison(before, after)
    assert report["wins"] == 72 and report["losses"] == 24
    assert report["relative_error_reduction"] == pytest.approx(0.4)
    assert report["panel_gates"]["failure_reduction"]
    assert not report["panel_gates"]["joint"]
    assert report["joint_delta_interval"][0] > 0
    after[next(iter(after))] = compare.Problem(yes, no, yes)
    assert not compare.comparison(before, after)["panel_gates"]["failure_reduction"]


def test_repetition_keeps_the_direct_control_separate_from_both_histories():
    cases = [
        confirmation.case_for(
            "checker", confirmation.Domain.CLOCK, screen.Skill.AUTHORITY, 1, selected, screen.Prompt.DECIDE, plain=plain
        )
        for selected, plain in [(True, False), (False, False), (True, True)]
    ]
    repeated = [compare.present(case, compare.Presentation.REPEAT) for case in cases]
    rows = {
        case.task.id: dict(
            flags={"unclosed_think": False},
            finish_reason="stop",
            answer="|".join(case.target[column] for column in case.columns),
            usage={"completion_tokens": 12},
        )
        for case in repeated
    }
    (problem,) = compare.problems(repeated, rows).values()
    assert problem.joint and problem.plain.solved
    for original, wrapped in zip(cases, repeated, strict=True):
        assert wrapped.task.messages == (*original.task.messages, original.task.messages[0])

    grouped = [compare.present(case, compare.Presentation.GROUP_REPEAT) for case in cases]
    assert compare.problems(grouped, rows) == compare.problems(repeated, rows)
    assert grouped[-1].task.messages == repeated[-1].task.messages
    for original, wrapped in zip(cases[:2], grouped[:2], strict=True):
        policy, backlog, restated = wrapped.task.messages
        assert policy == restated == original.task.messages[0]
        turns = [m["content"] for m in original.task.messages if m["role"] == "user"]
        assert backlog["role"] == "user"
        assert all(turn in backlog["content"] for turn in turns)

    checked = [compare.present(case, compare.Presentation.MEANING) for case in cases]
    assert compare.problems(checked, rows) == compare.problems(repeated, rows)
    for source, transformed in zip(grouped, checked, strict=True):
        assert transformed.task.messages[:-1] == source.task.messages[:-1]
        final = transformed.task.messages[-1]
        assert final["role"] == "system"
        assert final["content"].startswith(source.task.messages[0]["content"])
        assert "Match fields" in final["content"] and "office" not in final["content"]
