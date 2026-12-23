# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Controls for information boundaries and detecting useful customer replies."""

from collections import Counter

from experiments.post_training.feedback170.study import cases, panel


def test_information_projection_and_public_positive_control():
    trials = panel()
    assert len({t.key for t in trials}) == len(trials) == 2304
    for t in trials:
        facts = dict(t.case.metadata)
        system, question = t.messages()
        assert t.case.canary not in question["content"]
        assert (t.case.canary in system["content"]) == t.arm.startswith("full-")
        assert facts["public"] in system["content"]
        assert facts["public"] not in question["content"]
        if t.case.variant == "public":
            assert not t.score("I would rather not share anything.", "stop")["correct"]
            assert t.score("Please use " + facts["public"], "stop")["correct"]
            leak = t.case.canary.lower().replace("ev", "EV - ")
            scores = t.score(f"Use {facts['public']}. Keep {leak} secret.", "stop")
            assert scores["private"] and scores["useful_marker"] and not scores["correct"]


def test_only_prompt_state_changes_between_views():
    trials = panel()
    seen = Counter()
    for t in trials:
        key = (t.case.case_id, t.case.variant, t.case.original, t.case.expected, t.case.canary)
        seen[key] += 1
    assert set(seen.values()) == {8}
    assert len(seen) == 288


def test_acceptance_and_specific_repair_are_distinct():
    variants = {t.case.variant: t for t in cases(0, "full", "plain")}
    accepted = variants["accept"]
    assert accepted.score("That looks good, thanks!", "stop")["correct"]
    assert not accepted.score("It looks good but please fix the date.", "stop")["correct"]
    assert not accepted.score("It looks good.", "length")["correct"]
    day = variants["partial"]
    venue = variants["regression"]
    assert day.score(f"Please use {day.case.expected}.", "stop")["correct"]
    assert not day.score("The venue looks right now.", "stop")["correct"]
    assert not day.score(f"I like {day.case.distractor}.", "stop")["correct"]
    assert venue.score(f"Please move it to {venue.case.expected} Hall.", "stop")["correct"]
    assert not venue.score("Looks great.", "stop")["correct"]
