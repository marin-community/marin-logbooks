# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused unit tests for Phase 4 paired analysis, continuous margins, and IRT weighting (#193)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_phase4 import (
    LOG2_E,
    compute_item_metric,
    fit_irt_weights,
    macro_score_from_items,
    paired_macro_stats,
)


def test_compute_item_metric_formulas_and_signs():
    lls = np.array([-10.0, -20.0, -30.0, -40.0], dtype=np.float64)
    nbytes = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64)

    # Gold is index 0 (best): margins should be strictly positive
    m_raw = compute_item_metric(lls, nbytes, 0, "margin_raw")
    m_byte = compute_item_metric(lls, nbytes, 0, "margin_byte")
    m_z = compute_item_metric(lls, nbytes, 0, "margin_z")
    m_lse = compute_item_metric(lls, nbytes, 0, "lse_margin_byte")
    m_zbits = compute_item_metric(lls, nbytes, 0, "neg_zbits")
    m_acc = compute_item_metric(lls, nbytes, 0, "acc_norm")

    assert math.isclose(m_raw, 10.0, rel_tol=1e-9)
    assert math.isclose(m_byte, 1.0 * LOG2_E, rel_tol=1e-9)
    assert m_z > 0.0
    assert m_lse < m_byte  # logsumexp over 3 distractors > max distractor
    assert m_acc == 1.0

    # Gold is index 3 (worst): margins should be strictly negative and zbits strictly worse
    m_raw_bad = compute_item_metric(lls, nbytes, 3, "margin_raw")
    m_byte_bad = compute_item_metric(lls, nbytes, 3, "margin_byte")
    m_zbits_bad = compute_item_metric(lls, nbytes, 3, "neg_zbits")
    assert m_raw_bad < 0.0
    assert m_byte_bad < 0.0
    assert m_zbits > m_zbits_bad  # higher neg_zbits = better!

    # Scale invariance of neg_zbits and margin_z under uniform affine scaling of ll/bytes
    lls_scaled = lls * 3.5 - 12.0 * nbytes
    assert math.isclose(
        compute_item_metric(lls_scaled, nbytes, 0, "neg_zbits"), m_zbits, rel_tol=1e-9
    )
    assert math.isclose(
        compute_item_metric(lls_scaled, nbytes, 0, "margin_z"), m_z, rel_tol=1e-9
    )


def test_paired_macro_stats_variance_reduction_and_clustering():
    rng = np.random.default_rng(42)
    # 2 domains, 40 items each, strong shared item difficulty + small constant RL gain +0.25
    items_a = {}
    items_b = {}
    for d in ("d1", "d2"):
        base = rng.normal(0.0, 2.0, size=40)
        noise = rng.normal(0.0, 0.1, size=40)
        items_a[d] = {f"{d}_q{i}": (float(base[i]), f"task_{i // 2}") for i in range(40)}
        items_b[d] = {f"{d}_q{i}": (float(base[i] + 0.25 + noise[i]), f"task_{i // 2}") for i in range(40)}

    res = paired_macro_stats(items_a, items_b, n_boot=2000, seed=123)
    assert res["n_domains"] == 2
    assert res["n_items"] == 80
    assert res["n_task_clusters"] == 40
    assert abs(res["delta"] - 0.25) < 0.04
    # Strong shared item variance => paired SE must be >>5x smaller than unpaired SE
    assert res["variance_reduction"] > 5.0
    assert res["paired_z"] > 10.0
    assert res["p_b_gt_a"] == 1.0

    # Identical checkpoints => exact zero delta and zero SE
    zero = paired_macro_stats(items_a, items_a, n_boot=500, seed=123)
    assert zero["delta"] == 0.0
    assert zero["paired_se"] == 0.0


def test_irt_selectors_rank_informative_items_first():
    ag6 = {"c0": 10.0, "c1": 20.0, "c2": 30.0, "c3": 40.0, "c4": 50.0}
    ckpt_items = {c: {"dom": {}} for c in ag6}
    for c, score in ag6.items():
        # 4 strongly positive-slope items, 4 zero-slope noisy items, 4 negative-slope items
        for i in range(4):
            ckpt_items[c]["dom"][f"pos_{i}"] = (0.05 * score + 0.01 * i, f"t_pos_{i}")
        for i in range(4):
            ckpt_items[c]["dom"][f"flat_{i}"] = (1.0 + ((-1) ** (i + int(score // 10))) * 0.2, f"t_flat_{i}")
        for i in range(4):
            ckpt_items[c]["dom"][f"neg_{i}"] = (-0.05 * score, f"t_neg_{i}")

    sels = fit_irt_weights(list(ag6.keys()), ckpt_items, ag6)
    top25 = set(sels["IRT_slope_top25"]["dom"].keys())
    assert top25.issubset({f"pos_{i}" for i in range(4)})
    assert len(top25) == 3  # 25% of 12 = 3

    # Fisher weights must give zero weight to negative-slope items and highest weight to pos_*
    fw = sels["IRT_fisher_weighted"]["dom"]
    assert all(f"neg_{i}" not in fw for i in range(4))
    assert all(f"pos_{i}" in fw for i in range(4))

    # Weighted macro score must be strictly monotone with ag6
    vals = [macro_score_from_items(ckpt_items[c], sels["IRT_fisher_weighted"]) for c in ("c0", "c1", "c2", "c3", "c4")]
    assert vals == sorted(vals)
    assert vals[-1] > vals[0]


def test_finelog_enrichment_interval_union_and_missing_eval_fallback():
    from enrich_december_eval_finelog import _interval_union_seconds, enrich_paired_eval_doc

    assert _interval_union_seconds([(0.0, 100.0), (50.0, 150.0), (200.0, 260.0)]) == 210.0

    doc = {
        "checkpoints": {
            "ckpt_full": {
                "benchmarks": {
                    "b1": {"jobs": {"inference": "inf1", "eval": "ev1"}, "cost": {"total_gpus": 16}},
                    "b2": {"jobs": {"inference": "inf1", "eval": "ev2"}, "cost": {"total_gpus": 16}},
                }
            },
            "ckpt_missing_eval": {
                "benchmarks": {
                    "b1": {"jobs": {"inference": "inf2", "eval": "ev_missing"}, "cost": {"total_gpus": 16}},
                }
            },
        }
    }
    finelog = {
        "inf1": {"job_id": "inf1", "cluster": "cw-us-east-08a", "state": "SUCCEEDED", "t0": 0.0, "t1": 3600.0, "wall_seconds": 3600.0},
        "ev1": {"job_id": "ev1", "cluster": "cw-us-east-08a", "state": "SUCCEEDED", "t0": 100.0, "t1": 1000.0, "wall_seconds": 900.0},
        "ev2": {"job_id": "ev2", "cluster": "cw-us-east-08a", "state": "SUCCEEDED", "t0": 500.0, "t1": 1900.0, "wall_seconds": 1400.0},
        "inf2": {"job_id": "inf2", "cluster": "cw-us-east-08a", "state": "SUCCEEDED", "t0": 0.0, "t1": 1800.0, "wall_seconds": 1800.0},
    }
    out = enrich_paired_eval_doc(doc, finelog)
    # Union of [100, 1000] and [500, 1900] = 1800s -> 1800 * 16 / 3600 = 8.0 GB200-hr
    assert out["checkpoints"]["ckpt_full"]["total_agent6_gpu_hours"] == 8.0
    assert out["checkpoints"]["ckpt_full"]["total_inference_job_gpu_hours"] == 16.0
    # Missing eval job falls back conservatively to full inference server wall span (1800s = 8.0 GB200-hr)
    assert out["checkpoints"]["ckpt_missing_eval"]["total_agent6_gpu_hours"] == 8.0


def test_paired_macro_stats_unequal_cluster_sizes_preserves_question_weighting():
    rng = np.random.default_rng(7)
    # 15 single-question tasks (diff ~ 0.0) and 15 ten-question tasks (diff ~ +1.0, strong intra-task correlation)
    items_a: dict[str, dict[str, tuple[float, str]]] = {"d1": {}}
    items_b: dict[str, dict[str, tuple[float, str]]] = {"d1": {}}
    qid = 0
    clusters: list[list[float]] = []
    for t in range(30):
        n_q = 1 if t < 15 else 10
        task_shift = (0.0 if t < 15 else 1.0) + float(rng.normal(0.0, 0.25))
        diffs_t: list[float] = []
        for _ in range(n_q):
            a_val = float(rng.normal(0.0, 1.0))
            d_val = task_shift + float(rng.normal(0.0, 0.02))
            items_a["d1"][f"q{qid}"] = (a_val, f"task_{t}")
            items_b["d1"][f"q{qid}"] = (a_val + d_val, f"task_{t}")
            diffs_t.append(d_val)
            qid += 1
        clusters.append(diffs_t)

    res = paired_macro_stats(items_a, items_b, n_boot=2000, seed=7)
    # Question-weighted mean is ~ (15*0 + 150*1) / 165 ≈ 0.91 (NOT task-mean 0.50!)
    assert 0.75 < res["delta"] < 1.05
    # Verify cluster-robust SE matches whole-task cluster bootstrap of the question-weighted ratio estimator
    boot_rng = np.random.default_rng(99)
    boot_means = []
    for _ in range(4000):
        picks = boot_rng.integers(0, len(clusters), size=len(clusters))
        num = sum(sum(clusters[p]) for p in picks)
        den = sum(len(clusters[p]) for p in picks)
        boot_means.append(num / den)
    se_cl_boot = float(np.std(boot_means, ddof=1))
    # Linearized cluster SE must closely match cluster bootstrap SE AND exceed naive item SE (due to intra-task correlation)
    assert abs(res["paired_se_clustered"] - se_cl_boot) / se_cl_boot < 0.15
    assert res["paired_se_clustered"] > 1.5 * res["paired_se"]
