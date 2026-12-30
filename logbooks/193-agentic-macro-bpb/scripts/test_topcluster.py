# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused unit tests for top-cluster robustness metrics (analyze_topcluster.py)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_topcluster as tc


def test_pairwise_ordering_accuracy_sign_and_ties() -> None:
    y = np.array([10.0, 20.0, 30.0, 40.0])
    # Lower-is-better loss perfectly inverted -> 100% with sign=-1
    loss = np.array([4.0, 3.0, 2.0, 1.0])
    acc, conc, tot = tc.pairwise_ordering_accuracy(loss, y, sign=-1)
    assert tot == 6
    assert conc == 6.0
    assert acc == pytest.approx(1.0)

    # Tied predictor on one pair gives 0.5 credit
    loss_tie = np.array([4.0, 2.0, 2.0, 1.0])
    acc_t, conc_t, tot_t = tc.pairwise_ordering_accuracy(loss_tie, y, sign=-1)
    assert tot_t == 6
    assert conc_t == pytest.approx(5.5)
    assert acc_t == pytest.approx(5.5 / 6.0)


def test_oriented_spearman_inverts_loss_direction() -> None:
    x = np.array([3.0, 2.5, 2.0, 1.5, 1.0])
    y = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    assert tc.oriented_spearman(x, y, sign=-1) == pytest.approx(1.0)
    assert tc.oriented_spearman(x, y, sign=+1) == pytest.approx(-1.0)


def test_leave_weakest_k_out_drops_lowest_target_first() -> None:
    rows = [
        {"id": "weak", "y": 10.0, "loss": 5.0},
        {"id": "mid1", "y": 40.0, "loss": 2.0},
        {"id": "mid2", "y": 50.0, "loss": 2.5},
        {"id": "mid3", "y": 60.0, "loss": 2.2},
        {"id": "best", "y": 70.0, "loss": 2.1},
    ]
    curve = tc.leave_weakest_k_out(rows, "y", [("loss", -1)], min_remaining=4)
    assert len(curve) == 2
    assert curve[0]["k_dropped"] == 0
    assert curve[0]["min_target"] == 10.0
    assert curve[1]["k_dropped"] == 1
    assert curve[1]["just_dropped"] == "weak"
    assert curve[1]["min_target"] == 40.0
    # Dropping the weak outlier reduces apparent correlation
    assert curve[0]["loss"]["rho"] > curve[1]["loss"]["rho"]


def test_two_stage_filter_recall_and_regret() -> None:
    rows = [
        {"id": "m1", "y": 70.0, "gate": 1.0, "ranker": 90.0},
        {"id": "m2", "y": 60.0, "gate": 1.1, "ranker": 85.0},
        {"id": "m3", "y": 50.0, "gate": 1.2, "ranker": 80.0},
        {"id": "m4", "y": 20.0, "gate": 3.0, "ranker": 75.0},
        {"id": "m5", "y": 10.0, "gate": 3.5, "ranker": 70.0},
        {"id": "m6", "y": 5.0, "gate": 4.0, "ranker": 65.0},
    ]
    res = tc.evaluate_two_stage_filter(rows, "y", "gate", -1, 0.5, "ranker", +1)
    assert res["k_keep"] == 3
    assert res["gate_recall_topk"] == pytest.approx(1.0)
    assert res["true_best_survived"] is True
    assert res["top1_regret_pp"] == pytest.approx(0.0)
    assert res["survivors_eval"]["rho"] == pytest.approx(1.0)
    assert res["full_pool_two_stage_eval"]["rho"] == pytest.approx(1.0)
