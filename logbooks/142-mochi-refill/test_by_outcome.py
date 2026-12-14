# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from .by_outcome import counts


def test_model_failure_may_train_but_a_masked_failure_has_no_loss():
    def row(status, stop, reward, n):
        return dict(outcome=[status, "none", stop, None], reward=reward, bins={9: [n, 0, 0, 0, 0, n]})

    rows = [
        row("graded", "stop", 1, 32),
        row("submission_failure", "length", 0, 1024),
        row("unavailable", "error", 0, 0),
    ]
    result = counts(rows)
    assert result["all"] == dict(responses=3, length_stop=1, loss_tokens=1056, nonzero_tokens=1056, reward_sum=1)
    assert result["graded"]["loss_tokens"] == 32
    assert result["submission_failure"]["nonzero_tokens"] == 1024
    assert result["unavailable"]["loss_tokens"] == 0
