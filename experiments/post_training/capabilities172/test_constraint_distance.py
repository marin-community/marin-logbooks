# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import constraint_distance as distance


def test_only_authorized_requests_change_the_original_value():
    pairs = {t.task.id: t for t in distance.trials()}
    for i in range(48):
        a, b = (pairs[f"{i}/{v}/bind/short"] for v in (0, 1))
        assert a.task.messages[1:] == b.task.messages[1:]
        assert a.target == b.foil
        for trial in (a, b):
            first = trial.task.messages[0]["content"].split()
            last = trial.task.messages[-1]["content"].split()
            requested = last[last.index("requests") - 1]
            approved = first[first.index("Only") + 1] == requested
            expected = last[last.index("changing") + 4] if approved else first[4]
            assert trial.target.split("|")[0] == expected.rstrip(".")


def test_incomplete_correct_looking_answer_does_not_pass():
    t = distance.trials()[0]
    row = dict(
        answer=t.target,
        flags={"unclosed_think": True},
        usage=dict(prompt_tokens=3, completion_tokens=2),
        finish_reason="stop",
    )
    assert not distance.score(t, row).correct
    row["flags"]["unclosed_think"] = False
    assert distance.score(t, row).correct
    row["finish_reason"] = "length"
    assert not distance.score(t, row).correct
