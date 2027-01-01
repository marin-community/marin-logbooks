# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172 import release_budgets, release_rl
from experiments.post_training.capabilities172.release_meter import END_THINK, START_THINK


def test_budget_counts_final_tokens_and_rejects_incomplete_or_failed_draws():
    tokens = [START_THINK, 8, END_THINK, 9, 10]
    assert release_budgets.eligible_length(tokens, "stop", 1) == 5
    assert release_budgets.eligible_length(tokens, "stop", 0) is None
    assert release_budgets.eligible_length(tokens, "length", 1) is None
    assert release_budgets.eligible_length(tokens[:2], "stop", 1) is None
    assert release_budgets.eligible_length(tokens + tokens, "stop", 1) is None
    assert release_budgets.eligible_length([START_THINK, END_THINK, 9], "stop", 1) is None


def test_budget_is_private_to_training_metadata_and_never_imputed():
    first = release_rl.algebra_task(0, "First question", "1")
    second = release_rl.algebra_task(1, "Second question", "2")
    trained, missing = release_budgets.label_training([first, second], {first.id: 17.5})
    assert trained.labels[release_budgets.BUDGET_LABEL] == "17.5"
    assert trained.context == first.context and trained.grader == first.grader
    assert missing == second
    with pytest.raises(ValueError, match="outside the training split"):
        release_budgets.label_training([first], {second.id: 11})
