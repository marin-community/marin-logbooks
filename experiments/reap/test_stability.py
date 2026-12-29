# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from experiments.reap.mix import MIX
from experiments.reap.stability import stability


def tables(half_noise: float, samples: int = 100) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    shape = (3, 40, len(MIX), 2, 2)
    means = np.arange(1, 41)[None, :, None, None, None] + half_noise * rng.normal(size=(3, 40, 1, 2, 1))
    counts = np.full(shape, float(samples))
    return np.stack([counts, counts * means, counts * means], axis=-1), counts


def test_halves_that_agree_pass_and_the_kept_share_follows_the_choices():
    report = stability(*tables(half_noise=0), keeps=[30, 20])
    assert report["passes"] and report["covered"] == 1
    assert report["keeps"][20]["half_overlap_worst_layer"] == 1
    assert report["keeps"][20]["choices_kept"] == 0.5


def test_halves_that_disagree_or_thin_samples_fail():
    assert not stability(*tables(half_noise=30), keeps=[20])["passes"]
    assert not stability(*tables(half_noise=0, samples=2), keeps=[20])["passes"]
