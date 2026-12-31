# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .marker_policy import DIRECT, STOPS, THINK, constrain
from .release_meter import END_THINK as C
from .release_meter import START_THINK as O


def test_decode_through_competing_restarts_and_early_stops():
    output = []
    for choices in ([5, O], [C, O, *STOPS, 8], [O, *STOPS, C], [C, O, *STOPS, 9], [O, C, 128009]):
        logits = np.zeros(128256)
        logits[choices] = np.arange(len(choices), 0, -1)
        output.append(int(constrain([*THINK, 1], output, logits).argmax()))
    assert output == [O, 8, C, 9, 128009]


def test_direct_never_opens_or_closes():
    logits = np.arange(128256, dtype=float)
    for prefix in ([], [1, 2]):
        changed = constrain([*DIRECT, 1], prefix, logits.copy())
        assert np.flatnonzero(logits != changed).tolist() == [O, C]
        assert np.isneginf(changed[[O, C]]).all()
