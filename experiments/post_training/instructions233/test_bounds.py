# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import bounds, screen


def test_one_wrong_side_precludes_a_win_even_when_its_partner_has_not_arrived():
    trials = [
        screen.trial(screen.Skill.AUTHORITY, i, changed, screen.Prompt.NATIVE)
        for i in range(4)
        for changed in (False, True)
    ]
    rows = {
        t.task.id: {
            "answer": t.separator.join(t.expected),
            "finish_reason": "length" if t.pair == 1 else "stop",
            "flags": {"unclosed_think": False},
        }
        for t in trials
        if t.pair == 0 or (t.pair < 3 and t.changed)
    }
    # One complete success, one definite failure, one correct partial and one absent pair.
    assert bounds.bounds(trials, rows) == (1, 3, 4)
