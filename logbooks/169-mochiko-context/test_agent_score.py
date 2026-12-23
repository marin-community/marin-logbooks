# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .agent_score import Session, score_calls


class Parity:
    """A binary model with a 3:1 preference for the parity of visible history."""

    def score(self, tokens, positions, targets):
        parity = np.take_along_axis(np.cumsum(tokens, axis=1) % 2, positions, axis=1)
        return np.log(np.where(parity == targets, 0.75, 0.25))


def test_argument_continues_across_two_overlapping_windows():
    # A first call spans tokens 3,4,5. The second starts after a gap at 10.
    # With a four-token cap the predictors see 101, 10, 100, 11 respectively.
    doc = Session(
        0,
        2,
        np.array([12, 1]),
        np.array([3, 10]),
        np.array([1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]),
        np.array([3, 4, 5, 10]),
        np.array([0, 0, 0, 1]),
    )
    (short,) = score_calls(Parity(), [doc], cap=4, batch_tokens=4, devices=2)
    (long,) = score_calls(Parity(), [doc], cap=16, batch_tokens=16, devices=2)
    np.testing.assert_allclose(short, -np.log2([0.75 * 0.25 * 0.25, 0.75]))
    np.testing.assert_allclose(long, -np.log2([0.75 * 0.75 * 0.75, 0.25]))


def test_zero_token_call_still_contributes_its_bytes():
    # A token crossing the end boundary can be wholly assigned to the unscored shell.
    doc = Session(0, 1, np.array([2, 3]), np.array([1, 2]), np.array([0, 1, 1]), np.array([2]), np.array([1]))
    (bits,) = score_calls(Parity(), [doc], cap=4, batch_tokens=4, devices=1)
    np.testing.assert_allclose(bits, [0, -np.log2(0.75)])
    np.testing.assert_allclose(bits.sum() / doc.sizes.sum(), -np.log2(0.75) / 5)
