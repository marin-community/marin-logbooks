# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import cross_format, reminder, workshop


def test_identical_total_scores_can_hide_disjoint_successes():
    rule = workshop.Rule.SPEAKER
    text = reminder.Panel({("delivery", rule, 2): False, ("delivery", rule, 1): True}, 0, 342)
    files = reminder.Panel({("shell", rule, 1): False, ("shell", rule, 2): True}, 0, 625)
    result = cross_format.overlap(text, files)
    assert result["counts"] == {"speaker/10": 1, "speaker/01": 1}
    assert result["delta_interval"] == [-1.0, 1.0]
