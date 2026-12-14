# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from .matched_prompts import pairs


def test_use_family_and_id_and_preserve_the_full_clock():
    def arm(name, seconds, family):
        prompts = {("same", "0"): dict(groups=1, graded_nonzero=16), (family, "1"): dict(groups=1, graded_nonzero=4)}
        return dict(attempt=name, seconds=seconds, prompts=prompts)

    a, b = arm("a", 4, "one"), arm("b", 2, "two")
    p = pairs({"x": ("data", a), "y": ("data", b)})["x_vs_y"]
    assert p["x"]["shared"]["counts"]["groups"] == 1
    assert p["x"]["shared"]["per_second"]["graded_nonzero"] == 4
    assert p["y"]["shared"]["per_second"]["graded_nonzero"] == 8
    assert p["y"]["exclusive"]["per_second"]["graded_nonzero"] == 2
    with pytest.raises(AssertionError):
        pairs({"x": ("data", a), "y": ("other", b)})
    with pytest.raises(AssertionError):
        pairs({"x": ("data", a), "y": ("data", a)})
