"""Focused unit tests for Round 2 scripts (Parts 1, 2, 3 and adjudication)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPTS_DIR.parent / "data"
sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_round2 import correlation_summary, linear_r2, pairs_right, spearman_rho, wilson_ci95
from calibrate_a1_judge import SPLIT_SEED, stratified_dev_holdout_split
from score_hinted_gpqa_r2 import grade_mcq_fail_closed


def test_fail_closed_mcq_grader_rejects_length_stop() -> None:
    res = grade_mcq_fail_closed("Answer: B", "length", "B")
    assert res["correct"] == 0.0
    assert res["length_stop"] is True
    assert res["parsed"] is None


def test_fail_closed_mcq_grader_rejects_unclosed_think() -> None:
    res = grade_mcq_fail_closed("<|start_think|>Answer: A", "stop", "A")
    assert res["correct"] == 0.0
    assert res["parse_fail"] is True


def test_fail_closed_mcq_grader_accepts_closed_think_and_strict_answer() -> None:
    res = grade_mcq_fail_closed("<think>reasoning</think>\nFinal Answer: C", "stop", "C")
    assert res["correct"] == 1.0
    assert res["parsed"] == "C"
    assert res["length_stop"] is False
    assert res["parse_fail"] is False


def test_fail_closed_mcq_grader_rejects_wrong_boxed_answer() -> None:
    res = grade_mcq_fail_closed("Therefore \\boxed{D}", "stop", "A")
    assert res["correct"] == 0.0
    assert res["parsed"] == "D"
    assert res["parse_fail"] is False


def test_stratified_split_disjoint_and_deterministic() -> None:
    items = [
        {"id": f"item_{d}_{lbl}_{i:02d}", "domain": d, "label": lbl}
        for d in ("swe_repair", "terminal")
        for lbl in ("bad", "acceptable")
        for i in range(10)
    ]
    dev1, hold1 = stratified_dev_holdout_split(items, seed=SPLIT_SEED)
    dev2, hold2 = stratified_dev_holdout_split(items, seed=SPLIT_SEED)
    assert [x["id"] for x in dev1] == [x["id"] for x in dev2]
    assert [x["id"] for x in hold1] == [x["id"] for x in hold2]
    assert len(dev1) == 20 and len(hold1) == 20
    assert not ({x["id"] for x in dev1} & {x["id"] for x in hold1})


def test_sealed_adjudication_files_disjoint_and_blind() -> None:
    dev_adj = json.loads((DATA_DIR / "a1_dev_adjudication.json").read_text())
    hold_adj = json.loads((DATA_DIR / "a1_holdout_adjudication_blind.json").read_text())
    assert dev_adj["split"] == "dev"
    assert hold_adj["split"] == "holdout"
    assert hold_adj["blind_to_judge_outputs"] is True
    assert dev_adj["n_total"] == 150 and hold_adj["n_total"] == 150
    assert not (set(dev_adj["overrides"].keys()) & set(hold_adj["overrides"].keys()))
    for rec in dev_adj["changed_items"] + hold_adj["changed_items"]:
        assert rec["orig_label"] != rec["clean_label"]
        assert rec["reason"] and len(rec["reason"]) >= 20


def test_correlation_metrics() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert abs(spearman_rho(x, y) - 1.0) < 1e-12
    assert abs(linear_r2(x, y) - 1.0) < 1e-12
    pr = pairs_right(x, y, higher_x_better=True)
    assert pr["concordant"] == 10 and pr["total"] == 10 and pr["rate"] == 1.0
    cs = correlation_summary(x, y, higher_x_better=False, n_boot=200, seed=1)
    assert cs["rho"] == -1.0
    assert cs["pairs"]["concordant"] == 0 and cs["pairs"]["discordant"] == 10


def test_wilson_ci95_bounds() -> None:
    assert wilson_ci95(0, 0) is None
    lo, hi = wilson_ci95(0, 20) or (None, None)
    assert lo == 0.0 and 0.14 < hi < 0.20
    lo2, hi2 = wilson_ci95(54, 63) or (None, None)
    assert 0.74 < lo2 < 0.76 and 0.92 < hi2 < 0.93


def test_part3_report_excludes_infra_errors_in_valid_solve() -> None:
    report = json.loads((DATA_DIR / "round2_part3_report.json").read_text())
    models = report["part3_a3_real_harness"]["models"]
    assert len(models) == 7
    for m in models:
        for k in ("k0", "k50", "k75"):
            n_valid = m[f"{k}_n_valid"]
            n_err = m[f"{k}_n_infra_err"]
            assert n_valid + n_err == 19
            # Excluding infra errors as invalid can only raise or preserve solve rate
            assert m[f"{k}_valid_solve"] >= m[f"{k}_solve"] - 1e-4


def test_part2_report_has_all_5_snowball_24k_checkpoints() -> None:
    report = json.loads((DATA_DIR / "round2_part2_report.json").read_text())
    sb24 = [m for m in report["part2_hinted_gpqa"]["models"] if m.get("max_tokens") == 24576]
    assert len(sb24) == 5
    assert {m["model_id"] for m in sb24} == {
        "snowball-0921-sft",
        "snowball-1005-sft",
        "snowball-v0.1",
        "snowball-arm-a",
        "snowball-v0.2",
    }
    for m in sb24:
        assert 0.0 <= m["h0_length_stop_rate"] <= 1.0
        assert 0.0 <= m["rr_length_stop_rate"] <= 1.0
        assert 0.0 <= m["h0_parse_fail_rate"] <= 0.1
        assert 0.0 <= m["rr_parse_fail_rate"] <= 0.05
        assert m["h0_acc_excl_ls"] >= m["h0_acc"] - 1e-4
        assert m["rr_acc_excl_ls"] >= m["rr_hinted_acc"] - 1e-4
