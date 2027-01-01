# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused behavior tests for the COORD-0755 Snowball cohort scorer."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_phase2_variants import score_single_question_metric, select_candidate_positions
from score_snowball_cohort import (
    compute_serve_limits,
    is_infra_error_text,
    sanitize_a3_summary,
    score_zbits_and_acc_norm,
    select_hard_k6_positions,
    summarize_gpqa_rows,
)


def test_c10_helpers_match_phase2_reference_bit_for_bit() -> None:
    tiers = ["gold", "easy_domain", "near_miss", "same_trace", "hard_domain", "near_miss", "same_trace", "easy_domain"]
    ranks = [0, 0, 1, 0, 0, 0, 1, 1]
    assert select_hard_k6_positions(tiers, ranks, gold_pos=0, k=6) == select_candidate_positions(
        tiers, ranks, 0, pool_recipe="hard_only", k=6
    )
    lls = np.array([-120.4, -135.2, -98.7, -140.1, -110.3, -128.9], dtype=np.float64)
    nbytes = np.array([200.0, 210.0, 180.0, 240.0, 190.0, 205.0], dtype=np.float64)
    zb, ac = score_zbits_and_acc_norm(lls, nbytes, gold_local_idx=2)
    assert abs(zb - score_single_question_metric(lls, nbytes, 2, "zbits_norm")) < 1e-12
    assert ac == score_single_question_metric(lls, nbytes, 2, "acc_norm")


def test_compute_serve_limits_clamps_context_tiers() -> None:
    assert compute_serve_limits(32768) == (32768, 28672, 8192)
    assert compute_serve_limits(65536) == (65536, 61440, 8192)
    assert compute_serve_limits(262144) == (131072, 73728, 8192)


def test_summarize_gpqa_rows_excludes_infra_errors_and_invalidates_low_coverage() -> None:
    # 9 valid (6 correct, 1 length_stop=0, 2 wrong) + 1 infra_fail -> 90% valid coverage -> 6/9
    rows = [
        {"correct": 1.0, "length_stop": False, "parse_fail": False, "infra_fail": False, "completion_tokens": 500}
        for _ in range(6)
    ] + [
        {"correct": 0.0, "length_stop": True, "parse_fail": False, "infra_fail": False, "completion_tokens": 28672},
        {"correct": 0.0, "length_stop": False, "parse_fail": False, "infra_fail": False, "completion_tokens": 400},
        {"correct": 0.0, "length_stop": False, "parse_fail": True, "infra_fail": False, "completion_tokens": 300},
        {"correct": 0.0, "length_stop": False, "parse_fail": False, "infra_fail": True, "completion_tokens": 0},
    ]
    summary = summarize_gpqa_rows(rows, max_tokens=28672)
    assert summary["valid_run"] is True
    assert summary["n_valid"] == 9
    assert summary["n_infra_fail"] == 1
    assert abs(summary["accuracy_valid"] - (6.0 / 9.0)) < 1e-4

    # 30% infra failures -> run is invalid and accuracy_valid is None (never 0)
    bad_rows = rows[:7] + [rows[-1]] * 3
    bad_summary = summarize_gpqa_rows(bad_rows, max_tokens=28672)
    assert bad_summary["valid_run"] is False
    assert bad_summary["accuracy_valid"] is None


def test_sanitize_a3_summary_reclassifies_infra_and_invalidates_below_threshold() -> None:
    a3_raw = {
        "n_tasks": 5,
        "k_levels": [0, 50],
        "max_main_turns": 8,
        "episodes": [
            {"task_id": "t1", "k": 0, "solved": 1.0, "turns": 3, "infra_fail": False, "error": None},
            {"task_id": "t2", "k": 0, "solved": 0.0, "turns": 8, "infra_fail": False, "error": None},
            {"task_id": "t3", "k": 0, "solved": 0.0, "turns": 0, "infra_fail": False, "error": "HTTPStatusError: 503"},
            {"task_id": "t4", "k": 0, "solved": 1.0, "turns": 4, "infra_fail": False, "error": None},
            {"task_id": "t5", "k": 0, "solved": 0.0, "turns": 2, "infra_fail": False, "error": None},
            # k=50 has 2/5 infra failures -> 60% valid -> invalid
            {"task_id": "t1", "k": 50, "solved": 1.0, "turns": 2, "infra_fail": False, "error": None},
            {"task_id": "t2", "k": 50, "solved": 0.0, "turns": 0, "infra_fail": False, "error": "ReadTimeout"},
            {"task_id": "t3", "k": 50, "solved": 0.0, "turns": 0, "infra_fail": True, "error": "DaytonaError"},
            {"task_id": "t4", "k": 50, "solved": 1.0, "turns": 3, "infra_fail": False, "error": None},
            {"task_id": "t5", "k": 50, "solved": 0.0, "turns": 4, "infra_fail": False, "error": None},
        ],
    }
    clean = sanitize_a3_summary(a3_raw)
    assert is_infra_error_text("HTTPStatusError: 503") is True
    assert clean["by_k"]["0"]["valid_run"] is True
    assert clean["by_k"]["0"]["n_scored"] == 4
    assert clean["by_k"]["0"]["solve_rate_scored"] == 0.5
    assert clean["by_k"]["50"]["valid_run"] is False
    assert clean["by_k"]["50"]["solve_rate_scored"] is None
