# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.instructions233 import family_gains, guided_effect, reminder, workshop


def test_delivery_and_shell_share_one_draw_and_each_family_has_equal_weight():
    rule = workshop.Rule.SPEAKER
    keys = [("order", rule, 0), ("delivery", rule, 1), ("delivery", rule, 2), ("shell", rule, 1), ("shell", rule, 2)]
    initial = reminder.Panel(dict.fromkeys(keys, False), 0, 0)
    parent = reminder.Panel({k: k[0] == "order" for k in keys}, 0, 0)
    merge = reminder.Panel({k: k in (("delivery", rule, 1), ("shell", rule, 2)) for k in keys}, 0, 0)
    report = guided_effect.contrasts([initial, parent], [initial, merge], ("parent", "merge"))
    assert report["parent_gain"]["estimate"] == pytest.approx(1 / 3)
    # Each underlying delivery wins exactly once across its two interfaces.
    assert report["gain_difference"]["interval"] == pytest.approx([0, 0])
    del merge.joint[("shell", rule, 1)]
    with pytest.raises(ValueError, match="Mismatched Guided pairs"):
        guided_effect.contrasts([initial, parent], [initial, merge], ("parent", "merge"))


def test_opposite_gains_on_same_problems_cancel_before_task_resampling():
    keys = [("file", workshop.Rule.SPEAKER, n) for n in range(3)]
    start = reminder.Panel(dict.fromkeys(keys, False), 0, 0)
    one = reminder.Panel({k: k == keys[0] for k in keys}, 0, 0)
    two = reminder.Panel({k: k != keys[0] for k in keys}, 0, 0)
    runs = [family_gains.Comparison(start, one, start, two), family_gains.Comparison(start, two, start, one)]
    scores = family_gains.family_gains(runs)["file"]
    assert scores["differences"] == pytest.approx([1 / 3, -1 / 3])
    assert scores["task_interval"] == pytest.approx([0, 0])
    del two.joint[keys[0]]
    with pytest.raises(ValueError, match="Mismatched Guided problems"):
        family_gains.family_gains(runs)
