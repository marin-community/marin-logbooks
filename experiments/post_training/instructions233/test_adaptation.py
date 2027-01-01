# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.instructions233 import adaptation


def test_better_final_score_can_hide_smaller_training_gain():
    scores = {
        "parent": {"a": 0, "b": 0},
        "coldparent": {"b": 0.25, "a": 0.5},
        "snowball": {"b": 0.5, "a": 0.5},
        "coldmerge": {"a": 0.75, "b": 0.5},
    }
    result = adaptation.effects(scores)
    assert result["final_gap"]["estimate"] == 0.25
    # Both tasks have the same difference in gains despite different raw changes.
    assert result["gain_difference"] == {"estimate": -0.25, "interval": [-0.25, -0.25]}
    scores["coldmerge"] = {"a": 0.75, "c": 0.5}
    with pytest.raises(ValueError, match="Mismatched tasks"):
        adaptation.effects(scores)
