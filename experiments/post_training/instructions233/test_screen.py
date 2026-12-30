# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233.screen import Prompt, Skill, grade, trial


def test_fee_revision_and_quoted_quantity():
    # 67 badges at $5 plus the $26 fee reduced by $7. The quoted draft requests 54.
    keep = trial(Skill.COMPOSITION, 0, False, Prompt.NATIVE)
    edit = trial(Skill.COMPOSITION, 0, True, Prompt.NATIVE)
    assert grade(keep, "67 | 354 | Oak | D925 | East", "stop", False).correct
    assert grade(edit, "54|289|Oak|D925|East", "stop", False).correct
    stale = grade(edit, "54|354|Oak|D925|East", "stop", False)
    assert stale.units and stale.others and not stale.total and not stale.correct
    lost = grade(edit, "54|289|Ash|D925|East", "stop", False)
    assert lost.units and lost.total and not lost.others and not lost.correct
    assert not grade(keep, "54|289|Oak|D925|East", "stop", False).correct
    assert not grade(keep, "67|354|Oak|D925|East", "length", False).correct
    assert not grade(keep, "67|354|Oak|D925|East", "stop", True).correct
