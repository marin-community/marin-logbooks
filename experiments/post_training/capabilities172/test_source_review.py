# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172 import source_review


@pytest.mark.parametrize(
    ("reference", "first", "second", "result"),
    [
        ("1,200", ("clear", "1200.0"), ("clear", "1200"), "unanimous"),
        ("\u221212", ("clear", "-12"), ("clear", "-12"), "unanimous"),
        ("12", ("clear", "12"), ("ambiguous", "12"), "uncertain_question"),
        ("12", ("broken", "0"), ("clear", "12"), "uncertain_question"),
        ("12", ("clear", "12"), ("clear", "13"), "solvers_disagree"),
        ("12", ("clear", "13"), ("clear", "13"), "solvers_differ_from_key"),
    ],
)
def test_restriction_requires_unanimity_on_readability_and_value(reference, first, second, result):
    judgments = [{"quality": q, "answer": a} for q, a in (first, second)]
    assert source_review.classification(reference, *judgments) == result
