# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused behavior tests for the COORD-0755 Snowball cohort analyzer."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_snowball_cohort import (
    evaluate_predictor_suite,
    is_a3_episode_infra_fail,
    partial_spearman,
    spearman_and_kendall,
)


def test_is_a3_episode_infra_fail_distinguishes_attempt_timeout_from_preemption() -> None:
    """600s attempt timeout is a model failure (not infra); model/setup preemption is infra."""
    assert not is_a3_episode_infra_fail(
        {"error": "GradedRolloutInterrupted: Rollout interrupted during attempt", "infra_fail": True}
    )
    assert is_a3_episode_infra_fail(
        {"error": "GradedRolloutInterrupted: Rollout interrupted during model", "infra_fail": False}
    )
    assert is_a3_episode_infra_fail(
        {"error": "DaytonaError: sandbox creation failed", "infra_fail": False}
    )
    assert not is_a3_episode_infra_fail({"error": None, "infra_fail": False})


def test_partial_spearman_detects_stratum_confound() -> None:
    """When GPQA-D only tracks stratum mean and has zero signal within strata, partial_rho collapses near 0."""
    rng = np.random.default_rng(42)
    rows = []
    # Stratum L0: high GPQA (0.50..0.65), near-zero agentic (0.00..0.02)
    for i in range(12):
        rows.append({
            "short_id": f"l0_{i}",
            "stratum": "no_agentic",
            "agentic_exposure_level": 0,
            "has_agentic_training": False,
            "gpqa_d": 0.50 + 0.01 * i,
            "c10_plain_zbits": 3.20 - 0.002 * i,
            "c10_native_zbits": 3.20 - 0.002 * i,
            "a3_k50": 0.05 + 0.005 * float(rng.random()),
            "a3_k0": 0.01 * float(rng.random()),
        })
    # Stratum L3: GPQA uncorrelated with A3 k=0, while A3 k=50 tracks A3 k=0 monotonically
    for i in range(12):
        ag = 0.20 + 0.03 * i
        rows.append({
            "short_id": f"l3_{i}",
            "stratum": "agentic_rl_merge",
            "agentic_exposure_level": 3,
            "has_agentic_training": True,
            "gpqa_d": 0.70 - 0.01 * i,  # inversely ordered within L3
            "c10_plain_zbits": 2.95 - 0.015 * i,
            "c10_native_zbits": 2.95 - 0.015 * i,
            "a3_k50": 0.35 + 0.03 * i,
            "a3_k0": ag,
        })

    suite = evaluate_predictor_suite(rows, "a3_k0", matched_predictors=("gpqa_d", "c10_plain_zbits", "a3_k50"), n_boot=200)
    gpqa_full = suite["predictors"]["gpqa_d"]["full_cohort"]["rho"]
    gpqa_partial = suite["predictors"]["gpqa_d"]["partial_stratum_onehot"]["partial_rho"]
    a3_partial = suite["predictors"]["a3_k50"]["partial_stratum_onehot"]["partial_rho"]
    a3_l3 = suite["predictors"]["a3_k50"]["by_stratum"]["agentic_rl_merge"]["rho"]
    assert gpqa_full > 0.5
    assert gpqa_partial < 0.0
    assert a3_partial > 0.35
    assert a3_l3 == 1.0


def test_spearman_and_kendall_respect_sign_alignment() -> None:
    x = np.array([3.1, 3.0, 2.9, 2.8, 2.7], dtype=np.float64)
    y = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)
    res = spearman_and_kendall(x, y, higher_x_better=False, n_boot=200)
    assert res["rho"] == 1.0
    assert res["tau"] == 1.0
    # Partial controlling for unrelated constant noise remains +1.0
    p = partial_spearman(x, y, np.array([0.0, 1.0, 0.0, 1.0, 0.0]), higher_x_better=False, n_boot=200)
    assert p["partial_rho"] > 0.9
