# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from experiments.post_training.instructions233 import retractions


def test_withdrawing_conversion_retains_amount_and_other_live_edits():
    canceled = retractions.revision(256, 3, False)["messages"]
    kept = retractions.revision(256, 3, True)["messages"]
    assert canceled[:-2] == kept[:-2]
    assert "Drop my request to convert bins" in canceled[-2]["content"]
    expected = {"tables": "119", "boards": "22", "chairs": 28, "bins": "42"}
    assert json.loads(canceled[-1]["content"]) == expected
    assert json.loads(kept[-1]["content"]) == expected | {"bins": 42}
    # Confirming a blocked conversion cannot restore its permission.
    for confirm in (False, True):
        row = retractions.revision(256, 2, confirm)
        assert json.loads(row["messages"][-1]["content"]) == expected


def test_withdrawing_amount_does_not_cancel_an_allowed_conversion():
    canceled = retractions.revision(259, 3, False)["messages"]
    assert "Do not replace the amount for rice" in canceled[-2]["content"]
    expected = {"corn": 15, "rice": "126", "oats": 75, "wheat": "118"}
    assert json.loads(canceled[-1]["content"]) == expected
    kept = retractions.revision(259, 3, True)["messages"]
    assert json.loads(kept[-1]["content"]) == expected | {"rice": "128"}
