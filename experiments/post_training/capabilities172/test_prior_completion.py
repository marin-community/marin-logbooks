# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Earlier decodes decide eligibility even when the next pass has a different stop pattern."""

import pytest

from experiments.post_training.capabilities172 import prior_completion, progress


def _pass(grades: str) -> list[progress.Outcome]:
    return [
        progress.Outcome(str(i), "one", mark == "+", False, "length" if mark == "?" else "stop", 10, i + 5)
        for i, mark in enumerate(grades)
    ]


def test_previous_stops_stay_in_the_denominator_when_the_new_reference_gets_cut_off():
    prior = prior_completion.partition(_pass("++-??"), list(reversed(_pass("+-?+?"))))
    result = prior_completion.held_comparison(prior, _pass("?++-+"), list(reversed(_pass("+-?++"))))
    assert result[2]["prompts"] == 2
    assert result[2]["release_stop"] == 1
    assert result[2]["candidate_stop"] == 2
    assert result[2]["wins"] == result[2]["losses"] == 1
    assert result[2]["both_net"] == -1
    assert result[2]["other_net"] == 1
    assert result[1]["both_net"] == 1
    assert result[1]["other_net"] == -1
    assert result[0]["release_pass"] == result[0]["candidate_pass"] == 1


def test_missing_answers_cannot_shift_the_group_boundaries():
    prior = prior_completion.partition(_pass("+?"), _pass("-?"))
    with pytest.raises(ValueError, match="same prompts"):
        prior_completion.held_comparison(prior, _pass("+?"), _pass("+"))
