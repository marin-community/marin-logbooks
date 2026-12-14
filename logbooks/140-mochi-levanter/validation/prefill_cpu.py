# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Synthetic same-prefix controls for the observational prefill report."""

import json

import numpy as np
import pytest

from .prefill import prefill_diagnostic
from .val_checks import Trajectory, plan, replay_gaps, summary
from .validate_cpu import response


def logprob(difference):
    logits = np.array([difference, 0.0] + [-5.0] * 6)
    return dict(enumerate(logits - np.logaddexp.reduce(logits)))


def simulated(offset=0.0, peer_drift=False, teacher_shift=0.0):
    trajectories, gaps = {}, {}
    for arm in ("tp1", "tp1ds4"):
        trajectories[arm], gaps[arm] = [], []
        for d in plan():
            routes = np.broadcast_to(np.arange(8), (2, 48, 8)).copy()
            delta = float(peer_drift and arm == "tp1ds4" and d.ordinal % 2)
            student = logprob((8.0 + delta) / d.temperature)
            if delta:
                student[9] = student.pop(1)
            seq = Trajectory([0], [student], routes[:1].copy())
            if offset:
                routes[0, 19, 7] = 9
            raw = logprob(8.0 + offset + teacher_shift * (d.ordinal % 2))
            replay = response([99, 0], [77], routes)
            replay["choices"][0]["prompt_logprobs"] = [None, {str(k): {"logprob": v} for k, v in raw.items()}]
            trajectories[arm].append(seq)
            gaps[arm].append(replay_gaps(replay, [99], seq, d.temperature))
    return trajectories, gaps


def test_pair_controls_separate_temperature_and_shared_path_shift():
    for offset in (0.0, 0.5):
        sequences, gaps = simulated(offset)
        before = summary([row[0] for row in gaps["tp1"]])
        result = prefill_diagnostic(sequences, gaps)
        assert before == summary([row[0] for row in gaps["tp1"]])
        json.dumps(result, allow_nan=False)
        plain = result["tp1"]
        train = plain["regimes"]["train"]
        assert train["original"]["mean_odds"] == pytest.approx(offset / 0.7)
        assert train["mean_odds_without_teacher_temperature"] > 2
        assert train["mean_pair_probability_change"] < 0.0001
        assert train["repeat"]["generation_teacher"] == pytest.approx(offset)
        assert train["repeat"]["generation_repeat"] == train["repeat"]["teacher_repeat"] == 0
        assert train["cross_arm"]["generation_repeat"] == 0
        assert plain["route_overlap_by_layer"][19] == (0.875 if offset else 1)
        assert plain["contexts_over_mean_gate"] == (16 if offset else 0)


def test_pair_controls_count_missing_support():
    result = prefill_diagnostic(*simulated(peer_drift=True))
    for name in ("train", "eval", "unit_temperature"):
        plain = result["tp1"]["regimes"][name]
        assert plain["cross_arm"]["missing"] == plain["cross_arm"]["n"] > 0
        ds = result["tp1ds4"]["regimes"][name]
        assert ds["repeat"]["missing"] == ds["repeat"]["n"] > 0
        assert ds["repeat"]["generation_repeat"] == pytest.approx(1.0)


def test_teacher_only_shift_is_visible_even_if_cross_arm_check_agrees():
    result = prefill_diagnostic(*simulated(teacher_shift=0.5))
    for arm in result.values():
        for regime in arm["regimes"].values():
            assert regime["repeat"]["generation_repeat"] == 0
            assert regime["repeat"]["teacher_repeat"] == pytest.approx(0.5)
            assert regime["repeat"]["generation_teacher"] == pytest.approx(0.25)
            assert regime["cross_arm"]["teacher_repeat"] == 0
