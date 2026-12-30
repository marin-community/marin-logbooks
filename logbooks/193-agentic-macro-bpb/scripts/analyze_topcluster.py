# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Top-cluster robustness analysis for #193 (COORD-1745-USER-topcluster).

All strong-cluster cutoffs below were defined strictly from ground-truth benchmark
distributions (Agent-6, All-23, Overlap-2, October Agent-8) BEFORE inspecting any
C10, C10_plain, C12, GPQA, SuperGPQA, or Paloma predictor values.

Uses existing sealed #193 JSON artifacts only (no new evals, no S3 access).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data"
DEFAULT_OUT = DATA_DIR / "topcluster_report.json"

N_BOOT = 10_000
BOOT_SEED = 20261230

# ---------------------------------------------------------------------------
# Pre-specified strong-cluster rules (fixed BEFORE viewing predictor values)
# ---------------------------------------------------------------------------
# (a) 13 December external models (agent_6_mean):
#     - Primary (natural gap): agent_6_mean >= 50.0% (largest inter-model gap:
#       9.51 pp between #8 nemotron-3.5-super-vl at 54.08% and #9 gemma-4-31b-it
#       at 44.57%) -> n = 8.
#     - Sensitivity 1 (strict top half): top ceil(13/2) = 7 by agent_6_mean (>= 55%).
#     - Sensitivity 2 (all_23_mean natural gap): all_23_mean >= 50.0% (gap 7.92 pp
#       between gemma-4-31b-it 53.67% and nemotron-3-super 45.75%) -> n = 9.
# (b) 25-model December pool (13 Dec external + 12 Marin full-23, agent_6_mean):
#     - Primary (top half / all_23 >= 40%): top ceil(25/2) = 13 by agent_6_mean
#       (>= 33.5%, identically all models with all_23_mean >= 40.0%) -> n = 13.
#     - Sensitivity 1 (above weak tail): agent_6_mean >= 28.0% (gap 5.15 pp
#       between mochi-sft-400407 28.17% and command-a-plus 23.02%) -> n = 19.
#     - Sensitivity 2 (frontier cluster): agent_6_mean >= 50.0% -> n = 8.
# (c) 38-model pool (25 Dec + 13 Oct external; overlap_agent_2_mean = mean(ot_tblite, tb2)):
#     - Primary (top half): top 19 by overlap_agent_2_mean (>= 34.35%) -> n = 19.
#     - Sensitivity 1 (above weak/broken tail): overlap_agent_2_mean >= 20.0% -> n = 28.
#     - Sensitivity 2 (largest natural gap 10.40 pp): overlap_agent_2_mean >= 55.0% -> n = 8.
#     - October external (n = 12 excl. qwen3-next): top half oct_agent_8_mean >= 34.0% -> n = 6.
# (d) Within Marin families:
#     - Mochi full-23 (n = 7): all 7, post-SFT1 (n = 6, excl. mochi-sft-400407),
#       RL-5 (n = 5, 29.53-33.57%), top half (n = 4, >= 30.7%).
#     - Mochi Phase 4 expanded (n = 10, incl. big-mochi-rl-step105/150/200):
#       all 10, post-SFT1 (n = 9), top half (n = 5, >= 33.5%).
#     - Snowball full-23 (n = 5): all 5, trained cluster (n = 4, excl. undertrained
#       snowball-0921-sft at 7.05%, gap 7.60 pp), top 3 (>= 17.0%).
#     - Snowball all-13 (2-agent overlap swebench-ml + ds-1000): all 13 vs trained
#       cluster (n = 11, excl. snowball-0921-sft & degraded snowball-lean-100).
# (e) Base-model Paloma strong-cluster separation (13 base->post lineages):
#     - December base lineages (n = 6): all 6, natural-gap >= 37.0% (n = 4, gap 8.97 pp),
#       top half (n = 3).
#     - October base lineages (n = 8, incl. marin-snowball): all 8, trained >= 20.0%
#       (n = 6, gap 9.56 pp), top half >= 29.0% (n = 4).
#     - All 13 base lineages (overlap_agent_2_mean): all 13, non-near-zero >= 5.0% (n = 11),
#       top half (n = 7, >= 25.7%), frontier >= 35.0% (n = 6).


def oriented_spearman(x: np.ndarray, y: np.ndarray, sign: int = 1) -> float:
    if len(x) < 3:
        return float("nan")
    sx = sign * x
    if np.std(sx) == 0 or np.std(y) == 0:
        return float("nan")
    val = spearmanr(sx, y).statistic
    return float(val) if not math.isnan(val) else float("nan")


def pairwise_ordering_accuracy(x: np.ndarray, y: np.ndarray, sign: int = 1) -> tuple[float, float, int]:
    """Fraction of pairs (i, j) with y_i != y_j ordered correctly by sign * x.

    Ties in x receive 0.5 credit. Matches marin-logbooks#121 'pairs right'.
    Returns (accuracy, concordant_count, total_non_tied_y_pairs).
    """
    n = len(x)
    sx = sign * x
    concordant = 0.0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            dy = y[i] - y[j]
            if dy == 0:
                continue
            total += 1
            dx = sx[i] - sx[j]
            if dx == 0:
                concordant += 0.5
            elif (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                concordant += 1.0
    if total == 0:
        return float("nan"), 0.0, 0
    return concordant / total, concordant, total


def ols_r2(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    r = float(np.corrcoef(x, y)[0, 1])
    return r * r


def _batch_corr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a = A - A.mean(axis=1, keepdims=True)
    b = B - B.mean(axis=1, keepdims=True)
    den = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 1e-12, np.sum(a * b, axis=1) / den, np.nan)


def eval_predictor(
    x_list: list[float],
    y_list: list[float],
    sign: int = 1,
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Compute oriented Spearman rho + 95% bootstrap CI, pairwise accuracy + CI, and OLS R^2."""
    x = np.asarray(x_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.float64)
    n = len(x)
    rho = oriented_spearman(x, y, sign=sign)
    pair_acc, conc, tot = pairwise_ordering_accuracy(x, y, sign=sign)
    r2 = ols_r2(sign * x, y)

    rho_ci: list[float | None] = [None, None]
    pair_ci: list[float | None] = [None, None]
    if n >= 3 and not math.isnan(rho):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        sx_b = (sign * x)[idx]
        y_b = y[idx]
        rx = rankdata(sx_b, axis=1).astype(np.float64)
        ry = rankdata(y_b, axis=1).astype(np.float64)
        rhos = _batch_corr(rx, ry)
        valid = rhos[~np.isnan(rhos)]
        if len(valid) >= 100:
            lo, hi = np.percentile(valid, [2.5, 97.5])
            rho_ci = [round(float(lo), 4), round(float(hi), 4)]

        # Vectorized pairwise accuracy on bootstrap resamples (distinct original-index pairs)
        # Note: standard pairs bootstrap resamples models with replacement and scores all
        # non-tied y pairs among the resampled models.
        dx = sx_b[:, :, None] - sx_b[:, None, :]
        dy = y_b[:, :, None] - y_b[:, None, :]
        iu = np.triu_indices(n, k=1)
        dxu = dx[:, iu[0], iu[1]]
        dyu = dy[:, iu[0], iu[1]]
        mask = dyu != 0
        pos = ((dxu > 0) & (dyu > 0)) | ((dxu < 0) & (dyu < 0))
        tie = (dxu == 0) & mask
        num = pos.sum(axis=1) + 0.5 * tie.sum(axis=1)
        den = mask.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            accs = np.where(den > 0, num / den, np.nan)
        valid_a = accs[~np.isnan(accs)]
        if len(valid_a) >= 100:
            lo_a, hi_a = np.percentile(valid_a, [2.5, 97.5])
            pair_ci = [round(float(lo_a), 4), round(float(hi_a), 4)]

    return {
        "n": n,
        "rho": None if math.isnan(rho) else round(rho, 4),
        "rho_ci95": rho_ci,
        "rho_ci_excludes_0": bool(rho_ci[0] is not None and (rho_ci[0] > 0 or rho_ci[1] < 0)),
        "pairs_right": None if math.isnan(pair_acc) else round(pair_acc, 4),
        "pairs_concordant": conc,
        "pairs_total": tot,
        "pairs_ci95": pair_ci,
        "r2": None if math.isnan(r2) else round(r2, 4),
    }


def partial_rank_corr_boot(
    x_list: list[float],
    y_list: list[float],
    z_list: list[float],
    sign_x: int = 1,
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED + 7,
) -> dict[str, Any]:
    x = np.asarray(x_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.float64)
    z = np.asarray(z_list, dtype=np.float64)
    n = len(x)
    if n < 4:
        return {"n": n, "r_partial": None, "ci95": [None, None]}
    rx = rankdata(sign_x * x)
    ry = rankdata(y)
    rz = rankdata(z)
    if np.std(rx) == 0 or np.std(ry) == 0 or np.std(rz) == 0:
        return {"n": n, "r_partial": None, "ci95": [None, None]}
    rxy = float(np.corrcoef(rx, ry)[0, 1])
    rxz = float(np.corrcoef(rx, rz)[0, 1])
    ryz = float(np.corrcoef(ry, rz)[0, 1])
    den = math.sqrt(max(0.0, (1.0 - rxz * rxz) * (1.0 - ryz * ryz)))
    if den <= 1e-12:
        return {"n": n, "r_partial": None, "ci95": [None, None]}
    pt = float(np.clip((rxy - rxz * ryz) / den, -1.0, 1.0))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    rx_b = rankdata((sign_x * x)[idx], axis=1).astype(np.float64)
    ry_b = rankdata(y[idx], axis=1).astype(np.float64)
    rz_b = rankdata(z[idx], axis=1).astype(np.float64)
    b_xy = _batch_corr(rx_b, ry_b)
    b_xz = _batch_corr(rx_b, rz_b)
    b_yz = _batch_corr(ry_b, rz_b)
    b_den = np.sqrt(np.maximum(0.0, (1.0 - b_xz * b_xz) * (1.0 - b_yz * b_yz)))
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = np.where(b_den > 1e-9, np.clip((b_xy - b_xz * b_yz) / b_den, -1.0, 1.0), np.nan)
    valid = vals[~np.isnan(vals)]
    ci = [None, None]
    if len(valid) >= 100:
        lo, hi = np.percentile(valid, [2.5, 97.5])
        ci = [round(float(lo), 4), round(float(hi), 4)]
    return {"n": n, "r_partial": round(pt, 4), "ci95": ci}


def load_unified_models() -> dict[str, dict[str, Any]]:
    p2 = json.loads((DATA_DIR / "phase2_step2_report.json").read_text())
    p3 = json.loads((DATA_DIR / "phase3_report.json").read_text())
    dec = json.loads((DATA_DIR / "december_scores.json").read_text())
    p1 = json.loads((DATA_DIR / "analysis_report.json").read_text())
    p2s1 = json.loads((DATA_DIR / "phase2_step1_report.json").read_text())
    p4 = json.loads((DATA_DIR / "phase4_report.json").read_text())
    p4d = json.loads((DATA_DIR / "phase4_december_eval_paired.json").read_text())

    models: dict[str, dict[str, Any]] = {}
    for m in p2["models"]:
        mid = m["id"]
        ds = m.get("december_scores") or {}
        os_ = m.get("october_scores") or {}
        ot = ds.get("ot-tblite") if ds.get("ot-tblite") is not None else os_.get("ot-tblite-recovery")
        tb = ds.get("tb2") if ds.get("tb2") is not None else os_.get("tb2-recovery")
        ov2 = 0.5 * (ot + tb) if (ot is not None and tb is not None) else None

        rec: dict[str, Any] = {
            "id": mid,
            "cohorts": m.get("cohorts", []),
            "family": m.get("family"),
            "is_marin": "marin_step1" in m.get("cohorts", []),
            "is_dec_external": (
                ("december_baseline" in m.get("cohorts", []) or "december_matrix_extra" in m.get("cohorts", []))
                and "marin_step1" not in m.get("cohorts", [])
            ),
            "is_oct_external": "october_baseline" in m.get("cohorts", []) and "marin_step1" not in m.get("cohorts", []),
            # Targets
            "agent_6_mean": ds.get("agent_6_mean"),
            "all_23_mean": ds.get("all_23_mean"),
            "oct_agent_8_mean": os_.get("oct_agent_8_mean"),
            "ot_tblite_overlap": ot,
            "tb2_overlap": tb,
            "overlap_agent_2_mean": ov2,
            # Phase 2 metrics
            "C10": m["metrics"].get("C10_midlate_k6_hard_zbits"),
            "C10_ho": m["metrics"].get("C10_midlate_k6_hard_zbits__held_out"),
            "C12": m["metrics"].get("C12_midlate_k16_winrate"),
            "C12_ho": m["metrics"].get("C12_midlate_k16_winrate__held_out"),
            "timing_p2": m.get("timing"),
            "december_scores": ds,
            "october_scores": os_,
        }
        # Per-domain C10 and C12
        for dom, val in (m.get("metrics_by_domain", {}).get("C10_midlate_k6_hard_zbits") or {}).items():
            rec[f"C10_dom_{dom}"] = val
        for dom, val in (m.get("metrics_by_domain", {}).get("C12_midlate_k16_winrate") or {}).items():
            rec[f"C12_dom_{dom}"] = val

        # Non-agentic benchmarks (december or october fallback for gpqa/ifbench)
        rec["gpqa"] = ds.get("gpqa-diamond") if ds.get("gpqa-diamond") is not None else os_.get("gpqa-diamond")
        rec["supergpqa"] = ds.get("supergpqa-2500")
        rec["livecodebench"] = ds.get("livecodebench")
        rec["ifbench"] = ds.get("ifbench") if ds.get("ifbench") is not None else os_.get("ifbench")
        rec["chat_17_mean"] = ds.get("chat_17_mean")
        rec["arc_agi_2"] = ds.get("arc-agi-2")
        rec["imo_answerbench"] = ds.get("imo-answerbench")
        rec["physics_verified"] = ds.get("physics-verified")
        rec["frontierscience_olympiad"] = ds.get("frontierscience-olympiad")
        rec["longbench_v2"] = ds.get("longbench-v2")
        rec["mrcr"] = ds.get("mrcr") if ds.get("mrcr") is not None else os_.get("mrcr")
        rec["multichallenge"] = ds.get("multichallenge")
        rec["facts_grounding_v2"] = ds.get("facts-grounding-v2")
        rec["simpleqa_verified"] = ds.get("simpleqa-verified")
        rec["genomeqa"] = ds.get("genomeqa")

        # Merge Phase 3 metrics
        m3 = p3["models"].get(mid)
        if m3:
            rec["C10_plain"] = m3.get("c10_plain_full")
            rec["C10_plain_ho"] = m3.get("c10_plain_held_out")
            rec["C10_plain_acc"] = m3.get("c10_plain_acc_full")
            rec["paloma_macro_bpb"] = m3.get("paloma_macro_bpb")
            rec["uncheatable_macro_bpb"] = m3.get("uncheatable_macro_bpb")
            rec["timing_p3"] = m3.get("timing")
            for sub, sval in (m3.get("paloma_subsets") or {}).items():
                rec[f"paloma_{sub}"] = sval
            for sub, sval in (m3.get("uncheatable_subsets") or {}).items():
                rec[f"uncheatable_{sub}"] = sval

        models[mid] = rec

    # Merge Phase 1 macro metrics for Marin checkpoints
    for row in p1["summary_table"]:
        cid = row["id"]
        if cid not in models:
            sc = row.get("scores") or {}
            models[cid] = {
                "id": cid,
                "cohorts": ["marin_step1_partial"],
                "family": row.get("family"),
                "is_marin": True,
                "is_dec_external": False,
                "is_oct_external": False,
                "gpqa": sc.get("gpqa-diamond"),
                "december_scores": sc,
                "october_scores": {},
            }
        rec = models[cid]
        for k, v in (row.get("macro") or {}).items():
            rec[f"p1_{k}"] = v
        sc = row.get("scores") or {}
        if sc.get("swebench-multilingual") is not None and sc.get("ds-1000") is not None:
            rec["snowball_agent2_mean"] = 0.5 * (sc["swebench-multilingual"] + sc["ds-1000"])
        if all(sc.get(k) is not None for k in ("genomeqa", "gpqa-diamond", "swebench-multilingual", "ds-1000")):
            rec["snowball_4bench_mean"] = float(
                np.mean([sc["genomeqa"], sc["gpqa-diamond"], sc["swebench-multilingual"], sc["ds-1000"]])
            )

    # Merge Phase 4 metrics (M0..M9 + paired ag6_pct + big-mochi-rl)
    for cid, ag6_p4 in p4["ag6_pct"].items():
        if cid not in models:
            models[cid] = {
                "id": cid,
                "cohorts": ["marin_phase4"],
                "family": "mochi" if "mochi" in cid else "snowball",
                "is_marin": True,
                "is_dec_external": False,
                "is_oct_external": False,
                "december_scores": {},
                "october_scores": {},
            }
        models[cid]["ag6_p4"] = ag6_p4
    for mkey, mobj in p4["step1_and_fix_2a"].items():
        for cid, val in (mobj.get("scores_by_checkpoint") or {}).items():
            if cid in models:
                models[cid][f"p4_{mkey}"] = val

    # Check if p4d has per-benchmark scores for big-mochi-rl
    for cid, cobj in (p4d.get("checkpoints") or {}).items():
        if cid in models and isinstance(cobj, dict):
            models[cid]["p4_paired_benchmarks"] = cobj

    return models


# Predictor direction (+1 = higher is better, -1 = lower is better)
PREDICTOR_SPECS: list[tuple[str, str, int, str]] = [
    # (key, label, sign, group)
    ("C10", "C10 (zbits, template)", -1, "core"),
    ("C10_ho", "C10 held-out (zbits)", -1, "core"),
    ("C10_plain", "C10_plain (zbits, template-free)", -1, "core"),
    ("C10_plain_ho", "C10_plain held-out (zbits)", -1, "core"),
    ("C10_plain_acc", "C10_plain choice accuracy", +1, "candidate_choice"),
    ("C12", "C12 (k=16 harder distractors, winrate)", +1, "candidate_choice"),
    ("C12_ho", "C12 held-out (k=16 winrate)", +1, "candidate_choice"),
    ("C10_dom_swe_repair", "C10 domain: swe_repair", -1, "per_domain"),
    ("C10_dom_terminal", "C10 domain: terminal", -1, "per_domain"),
    ("C10_dom_browsing_search", "C10 domain: browsing_search", -1, "per_domain"),
    ("C10_dom_math_code", "C10 domain: math_code", -1, "per_domain"),
    ("C10_dom_long_context_retrieval", "C10 domain: long_context_retrieval", -1, "per_domain"),
    ("C12_dom_swe_repair", "C12 domain: swe_repair", +1, "per_domain"),
    ("C12_dom_terminal", "C12 domain: terminal", +1, "per_domain"),
    ("C12_dom_browsing_search", "C12 domain: browsing_search", +1, "per_domain"),
    ("C12_dom_math_code", "C12 domain: math_code", +1, "per_domain"),
    ("C12_dom_long_context_retrieval", "C12 domain: long_context_retrieval", +1, "per_domain"),
    ("paloma_macro_bpb", "Paloma macro BPB (16 subsets)", -1, "pretrain_loss"),
    ("uncheatable_macro_bpb", "Uncheatable-eval BPB (7 subsets)", -1, "pretrain_loss"),
    ("paloma_dolma_100_programing_languages", "Paloma subset: programming languages", -1, "pretrain_subset"),
    ("paloma_m2d2_s2orc_unsplit", "Paloma subset: S2ORC academic", -1, "pretrain_subset"),
    ("paloma_c4_en", "Paloma subset: C4-en", -1, "pretrain_subset"),
    ("paloma_wikitext_103", "Paloma subset: WikiText-103", -1, "pretrain_subset"),
    ("uncheatable_github_python", "Uncheatable subset: GitHub Python", -1, "pretrain_subset"),
    ("uncheatable_github_cpp", "Uncheatable subset: GitHub C++", -1, "pretrain_subset"),
    ("uncheatable_arxiv_computer_science", "Uncheatable subset: arXiv CS", -1, "pretrain_subset"),
    ("uncheatable_arxiv_physics", "Uncheatable subset: arXiv Physics", -1, "pretrain_subset"),
    ("gpqa", "GPQA-Diamond", +1, "benchmark"),
    ("supergpqa", "SuperGPQA-2500", +1, "benchmark"),
    ("livecodebench", "LiveCodeBench", +1, "benchmark"),
    ("ifbench", "IFBench", +1, "benchmark"),
    ("arc_agi_2", "ARC-AGI-2", +1, "benchmark"),
    ("imo_answerbench", "IMO-AnswerBench", +1, "benchmark"),
    ("physics_verified", "Physics-Verified", +1, "benchmark"),
    ("frontierscience_olympiad", "FrontierScience-Olympiad", +1, "benchmark"),
    ("longbench_v2", "LongBench-v2", +1, "benchmark"),
    ("mrcr", "MRCR", +1, "benchmark"),
    ("multichallenge", "MultiChallenge", +1, "benchmark"),
    ("facts_grounding_v2", "Facts-Grounding-v2", +1, "benchmark"),
    ("chat_17_mean", "Chat-17 mean (non-agentic)", +1, "benchmark"),
]


def evaluate_panel(
    rows: list[dict[str, Any]],
    target_key: str,
    specs: list[tuple[str, str, int, str]],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_models": len(rows),
        "target": target_key,
        "model_ids": [r["id"] for r in rows],
        "target_range": [round(min(r[target_key] for r in rows), 2), round(max(r[target_key] for r in rows), 2)],
        "predictors": {},
    }
    for key, label, sign, group in specs:
        sub = [(r[key], r[target_key]) for r in rows if r.get(key) is not None and r.get(target_key) is not None]
        if len(sub) < 3:
            continue
        xs, ys = zip(*sub)
        res = eval_predictor(list(xs), list(ys), sign=sign)
        res["label"] = label
        res["sign"] = sign
        res["group"] = group
        out["predictors"][key] = res

    # Rank-average combinations (equal weight, zero fitted parameters!)
    combos = [
        ("combo_C10_GPQA", "Rank-avg(C10 + GPQA)", [("C10", -1), ("gpqa", +1)]),
        ("combo_C10_SuperGPQA", "Rank-avg(C10 + SuperGPQA)", [("C10", -1), ("supergpqa", +1)]),
        ("combo_C10_LCB", "Rank-avg(C10 + LiveCodeBench)", [("C10", -1), ("livecodebench", +1)]),
        ("combo_C10_C12", "Rank-avg(C10 + C12)", [("C10", -1), ("C12", +1)]),
        ("combo_GPQA_LCB", "Rank-avg(GPQA + LiveCodeBench)", [("gpqa", +1), ("livecodebench", +1)]),
        ("combo_SuperGPQA_LCB", "Rank-avg(SuperGPQA + LiveCodeBench)", [("supergpqa", +1), ("livecodebench", +1)]),
        ("combo_C10_PalomaCode", "Rank-avg(C10 + Paloma-Code)", [("C10", -1), ("paloma_dolma_100_programing_languages", -1)]),
        ("combo_C10_UnchPy", "Rank-avg(C10 + Uncheatable-Python)", [("C10", -1), ("uncheatable_github_python", -1)]),
    ]
    out["combinations"] = {}
    for ckey, clabel, parts in combos:
        sub_rows = [r for r in rows if all(r.get(pk) is not None for pk, _ in parts) and r.get(target_key) is not None]
        if len(sub_rows) < 3:
            continue
        rank_sum = np.zeros(len(sub_rows), dtype=np.float64)
        for pk, sgn in parts:
            vals = np.array([sgn * r[pk] for r in sub_rows], dtype=np.float64)
            rank_sum += rankdata(vals)
        ys = [r[target_key] for r in sub_rows]
        res = eval_predictor(list(rank_sum), ys, sign=+1)
        res["label"] = clabel
        out["combinations"][ckey] = res

    # Partial correlations controlling for GPQA and SuperGPQA
    partials = {}
    for cov_key in ("gpqa", "supergpqa", "livecodebench", "paloma_macro_bpb"):
        sub = [
            (r["C10"], r[target_key], r[cov_key])
            for r in rows
            if r.get("C10") is not None and r.get(target_key) is not None and r.get(cov_key) is not None
        ]
        if len(sub) >= 4:
            xs, ys, zs = zip(*sub)
            partials[f"C10_given_{cov_key}"] = partial_rank_corr_boot(list(xs), list(ys), list(zs), sign_x=-1)
    out["partials"] = partials
    return out


def leave_weakest_k_out(
    rows: list[dict[str, Any]],
    target_key: str,
    predictor_keys: list[tuple[str, int]],
    min_remaining: int = 4,
) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda r: r[target_key])
    n = len(ordered)
    curve = []
    for k in range(0, max(0, n - min_remaining) + 1):
        rem = ordered[k:]
        dropped = ordered[k - 1]["id"] if k > 0 else None
        entry: dict[str, Any] = {
            "k_dropped": k,
            "n_remaining": len(rem),
            "just_dropped": dropped,
            "min_target": round(rem[0][target_key], 2),
            "max_target": round(rem[-1][target_key], 2),
        }
        for pk, sgn in predictor_keys:
            sub = [(r[pk], r[target_key]) for r in rem if r.get(pk) is not None]
            if len(sub) >= 3:
                xs, ys = zip(*sub)
                ev = eval_predictor(list(xs), list(ys), sign=sgn, n_boot=5000)
                entry[pk] = {
                    "n": ev["n"],
                    "rho": ev["rho"],
                    "ci95": ev["rho_ci95"],
                    "pairs_right": ev["pairs_right"],
                    "r2": ev["r2"],
                }
        curve.append(entry)
    return curve


def evaluate_two_stage_filter(
    rows: list[dict[str, Any]],
    target_key: str,
    gate_key: str,
    gate_sign: int,
    keep_frac: float,
    ranker_key: str,
    ranker_sign: int,
) -> dict[str, Any]:
    """Two-stage strategy: use cheap gate to drop bottom (1-keep_frac), rank survivors with ranker."""
    sub = [r for r in rows if r.get(gate_key) is not None and r.get(ranker_key) is not None and r.get(target_key) is not None]
    n = len(sub)
    k_keep = max(3, int(math.ceil(n * keep_frac)))
    by_gate = sorted(sub, key=lambda r: gate_sign * r[gate_key], reverse=True)
    survivors = by_gate[:k_keep]
    dropped = by_gate[k_keep:]
    true_top_k = {r["id"] for r in sorted(sub, key=lambda r: r[target_key], reverse=True)[:k_keep]}
    true_best = max(sub, key=lambda r: r[target_key])
    surv_ids = {r["id"] for r in survivors}
    recall_topk = len(surv_ids & true_top_k) / k_keep
    best_survived = true_best["id"] in surv_ids

    # Ranker among survivors
    ev_surv = eval_predictor(
        [r[ranker_key] for r in survivors],
        [r[target_key] for r in survivors],
        sign=ranker_sign,
    )
    picked = max(survivors, key=lambda r: ranker_sign * r[ranker_key])
    regret = round(true_best[target_key] - picked[target_key], 2)

    # Composite full-pool ordering: survivors ranked by ranker above dropped ranked by gate
    surv_sorted = sorted(survivors, key=lambda r: ranker_sign * r[ranker_key], reverse=True)
    drop_sorted = sorted(dropped, key=lambda r: gate_sign * r[gate_key], reverse=True)
    full_order = surv_sorted + drop_sorted
    # Assign descending synthetic rank score
    score_map = {r["id"]: float(n - i) for i, r in enumerate(full_order)}
    ev_full = eval_predictor([score_map[r["id"]] for r in sub], [r[target_key] for r in sub], sign=+1)

    return {
        "n_total": n,
        "k_keep": k_keep,
        "gate": gate_key,
        "ranker": ranker_key,
        "gate_recall_topk": round(recall_topk, 4),
        "true_best_survived": best_survived,
        "picked_id": picked["id"],
        "picked_target": round(picked[target_key], 2),
        "true_best_id": true_best["id"],
        "true_best_target": round(true_best[target_key], 2),
        "top1_regret_pp": regret,
        "survivors_eval": ev_surv,
        "full_pool_two_stage_eval": ev_full,
    }


def evaluate_base_paloma() -> dict[str, Any]:
    p3 = json.loads((DATA_DIR / "phase3_report.json").read_text())
    pairs = p3["base_to_post_pairs"]

    # Enrich each base pair with overlap_agent_2_mean and base Paloma/Uncheatable subsets
    enriched = []
    for row in pairs:
        r = dict(row)
        ot = r.get("post_ot_tblite_overlap")
        tb = r.get("post_tb2_overlap")
        r["overlap_agent_2_mean"] = 0.5 * (ot + tb) if (ot is not None and tb is not None) else None
        bm = p3["models"].get(r["base_id"]) or {}
        for sub, sval in (bm.get("paloma_subsets") or {}).items():
            r[f"base_paloma_{sub}"] = sval
        for sub, sval in (bm.get("uncheatable_subsets") or {}).items():
            r[f"base_uncheatable_{sub}"] = sval
        r["base_C10_plain_acc"] = bm.get("c10_plain_acc_full")
        enriched.append(r)

    base_specs = [
        ("base_paloma_macro_bpb", "Base Paloma macro BPB", -1, "pretrain_loss"),
        ("base_uncheatable_macro_bpb", "Base Uncheatable macro BPB", -1, "pretrain_loss"),
        ("base_C10_plain", "Base C10_plain (zbits)", -1, "core"),
        ("base_C10_plain_acc", "Base C10_plain choice accuracy", +1, "candidate_choice"),
        ("base_paloma_dolma_100_programing_languages", "Base Paloma: programming languages", -1, "pretrain_subset"),
        ("base_paloma_m2d2_s2orc_unsplit", "Base Paloma: S2ORC", -1, "pretrain_subset"),
        ("base_uncheatable_github_python", "Base Uncheatable: GitHub Python", -1, "pretrain_subset"),
        ("base_uncheatable_arxiv_computer_science", "Base Uncheatable: arXiv CS", -1, "pretrain_subset"),
    ]

    dec_pairs = [r for r in enriched if r.get("post_agent_6_mean") is not None]
    oct_pairs = [r for r in enriched if r.get("post_oct_agent_8_mean") is not None]
    all_pairs = [r for r in enriched if r.get("overlap_agent_2_mean") is not None]

    # Helper using pair_id as id
    def prep(rows: list[dict[str, Any]], tkey: str) -> list[dict[str, Any]]:
        res = []
        for r in sorted(rows, key=lambda x: -x[tkey]):
            c = dict(r)
            c["id"] = r["pair_id"]
            res.append(c)
        return res

    dec_all = prep(dec_pairs, "post_agent_6_mean")
    oct_all = prep(oct_pairs, "post_oct_agent_8_mean")
    pool_all = prep(all_pairs, "overlap_agent_2_mean")

    out: dict[str, Any] = {
        "lineages_table": [
            {
                "pair_id": r["pair_id"],
                "base_id": r["base_id"],
                "post_id": r["post_id_primary"],
                "cohorts": r["policy_cohorts"],
                "post_agent_6_mean": r["post_agent_6_mean"],
                "post_all_23_mean": r["post_all_23_mean"],
                "post_oct_agent_8_mean": r["post_oct_agent_8_mean"],
                "overlap_agent_2_mean": round(r["overlap_agent_2_mean"], 2) if r["overlap_agent_2_mean"] is not None else None,
                "base_paloma_macro_bpb": round(r["base_paloma_macro_bpb"], 4),
                "base_uncheatable_macro_bpb": round(r["base_uncheatable_macro_bpb"], 4),
                "base_C10_plain": round(r["base_C10_plain"], 4),
            }
            for r in pool_all
        ],
        "panels": {
            "dec_base_all_n6_ag6": evaluate_panel(dec_all, "post_agent_6_mean", base_specs),
            "dec_base_strong_gap_n4_ag6": evaluate_panel(
                [r for r in dec_all if r["post_agent_6_mean"] >= 37.0], "post_agent_6_mean", base_specs
            ),
            "dec_base_top_half_n3_ag6": evaluate_panel(dec_all[:3], "post_agent_6_mean", base_specs),
            "dec_base_all_n6_all23": evaluate_panel(dec_all, "post_all_23_mean", base_specs),
            "dec_base_strong_gap_n4_all23": evaluate_panel(
                [r for r in dec_all if r["post_agent_6_mean"] >= 37.0], "post_all_23_mean", base_specs
            ),
            "oct_base_all_n8_oct8": evaluate_panel(oct_all, "post_oct_agent_8_mean", base_specs),
            "oct_base_trained_gap_n6_oct8": evaluate_panel(
                [r for r in oct_all if r["post_oct_agent_8_mean"] >= 20.0], "post_oct_agent_8_mean", base_specs
            ),
            "oct_base_top_half_n4_oct8": evaluate_panel(oct_all[:4], "post_oct_agent_8_mean", base_specs),
            "pooled_base_all_n13_ov2": evaluate_panel(pool_all, "overlap_agent_2_mean", base_specs),
            "pooled_base_nonzero_n11_ov2": evaluate_panel(
                [r for r in pool_all if r["overlap_agent_2_mean"] >= 5.0], "overlap_agent_2_mean", base_specs
            ),
            "pooled_base_top_half_n7_ov2": evaluate_panel(pool_all[:7], "overlap_agent_2_mean", base_specs),
            "pooled_base_frontier_n6_ov2": evaluate_panel(
                [r for r in pool_all if r["overlap_agent_2_mean"] >= 35.0], "overlap_agent_2_mean", base_specs
            ),
            "pooled_base_all_n13_ot_tblite": evaluate_panel(pool_all, "post_ot_tblite_overlap", base_specs),
            "pooled_base_top_half_n7_ot_tblite": evaluate_panel(pool_all[:7], "post_ot_tblite_overlap", base_specs),
        },
        "leave_weakest_k_out_pooled13": leave_weakest_k_out(
            pool_all,
            "overlap_agent_2_mean",
            [("base_paloma_macro_bpb", -1), ("base_uncheatable_macro_bpb", -1), ("base_C10_plain", -1)],
            min_remaining=4,
        ),
        "leave_weakest_k_out_oct8": leave_weakest_k_out(
            oct_all,
            "post_oct_agent_8_mean",
            [("base_paloma_macro_bpb", -1), ("base_uncheatable_macro_bpb", -1), ("base_C10_plain", -1)],
            min_remaining=4,
        ),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Top-cluster robustness analysis for #193")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    models = load_unified_models()

    # Build panels strictly by pre-specified ground-truth rules
    dec_ext = sorted([m for m in models.values() if m["is_dec_external"] and m.get("agent_6_mean") is not None], key=lambda r: -r["agent_6_mean"])
    dec_25 = sorted([m for m in models.values() if m.get("agent_6_mean") is not None], key=lambda r: -r["agent_6_mean"])
    pool_38 = sorted([m for m in models.values() if m.get("overlap_agent_2_mean") is not None], key=lambda r: -r["overlap_agent_2_mean"])
    oct_12 = sorted(
        [m for m in models.values() if m["is_oct_external"] and m.get("oct_agent_8_mean") is not None and m["id"] != "oct-qwen3-next-80b"],
        key=lambda r: -r["oct_agent_8_mean"],
    )
    mochi_7 = sorted([m for m in dec_25 if m["family"] == "mochi"], key=lambda r: -r["agent_6_mean"])
    mochi_10 = sorted([m for m in models.values() if m["family"] == "mochi" and m.get("ag6_p4") is not None], key=lambda r: -r["ag6_p4"])
    snowball_5 = sorted([m for m in dec_25 if m["family"] == "snowball"], key=lambda r: -r["agent_6_mean"])
    snowball_13 = sorted(
        [m for m in models.values() if m["family"] == "snowball" and m.get("snowball_agent2_mean") is not None],
        key=lambda r: -r["snowball_agent2_mean"],
    )

    # Phase 1 + Phase 4 extra specs for Marin checkpoints
    marin_extra_specs = PREDICTOR_SPECS + [
        ("p1_whole_assistant_bpb", "Phase 1 Variant A: whole-assistant BPB", -1, "length_norm"),
        ("p1_decisive_bpb", "Phase 1 Variant B: decisive-token BPB", -1, "length_norm"),
        ("p1_decisive_nothink_bpb", "Phase 1 Variant B: decisive no-think BPB", -1, "length_norm"),
        ("p1_action_choice_bits_norm", "Phase 1 Variant C: choice bits (byte-norm)", -1, "length_norm"),
        ("p1_action_choice_acc", "Phase 1 Variant C: choice acc (raw)", +1, "candidate_choice"),
        ("p1_action_choice_acc_norm", "Phase 1 Variant C: choice acc (byte-norm)", +1, "length_norm"),
        ("p1_fail_minus_success_decisive_bpb", "Phase 1 Variant D: fail-minus-success decisive BPB", +1, "candidate_choice"),
        ("p4_M0_c10_zbits", "Phase 4 M0: C10 (-zbits)", +1, "phase4_margin"),
        ("p4_M1_margin_hardest_k6_raw", "Phase 4 M1: hardest-k6 margin (raw)", +1, "phase4_margin"),
        ("p4_M2_margin_hardest_k6_byte", "Phase 4 M2: hardest-k6 margin (byte-norm)", +1, "phase4_margin"),
        ("p4_M3_margin_hardest_k6_zscore", "Phase 4 M3: hardest-k6 margin (z-score)", +1, "phase4_margin"),
        ("p4_M4_lse_margin_k6_byte", "Phase 4 M4: logsumexp margin (byte-norm)", +1, "phase4_margin"),
        ("p4_M5_margin_hardest_k16_byte", "Phase 4 M5: hardest-k16 margin (byte-norm)", +1, "phase4_margin"),
        ("p4_M6_zbits_k16", "Phase 4 M6: k16 (-zbits)", +1, "phase4_margin"),
        ("p4_M7_acc_k6", "Phase 4 M7: k6 choice acc", +1, "phase4_margin"),
        ("p4_M8_margin_allsteps_1500", "Phase 4 M8: all-steps 1500 margin", +1, "phase4_margin"),
        ("p4_M9_zbits_allsteps_1500", "Phase 4 M9: all-steps 1500 (-zbits)", +1, "phase4_margin"),
    ]

    panels = {
        # (a) 13 December external
        "dec_ext_all_n13": evaluate_panel(dec_ext, "agent_6_mean", PREDICTOR_SPECS),
        "dec_ext_strong_gap_n8": evaluate_panel([r for r in dec_ext if r["agent_6_mean"] >= 50.0], "agent_6_mean", PREDICTOR_SPECS),
        "dec_ext_top_half_n7": evaluate_panel(dec_ext[:7], "agent_6_mean", PREDICTOR_SPECS),
        "dec_ext_all23_ge50_n9": evaluate_panel([r for r in dec_ext if (r.get("all_23_mean") or 0) >= 50.0], "agent_6_mean", PREDICTOR_SPECS),
        # (b) 25-model December pool
        "dec_25_all_n25": evaluate_panel(dec_25, "agent_6_mean", PREDICTOR_SPECS),
        "dec_25_top_half_n13": evaluate_panel(dec_25[:13], "agent_6_mean", PREDICTOR_SPECS),
        "dec_25_above_tail_n19": evaluate_panel([r for r in dec_25 if r["agent_6_mean"] >= 28.0], "agent_6_mean", PREDICTOR_SPECS),
        # (c) 38-model pool & October external
        "pool_38_all_n38_ov2": evaluate_panel(pool_38, "overlap_agent_2_mean", PREDICTOR_SPECS),
        "pool_38_top_half_n19_ov2": evaluate_panel(pool_38[:19], "overlap_agent_2_mean", PREDICTOR_SPECS),
        "pool_38_above_tail_n28_ov2": evaluate_panel([r for r in pool_38 if r["overlap_agent_2_mean"] >= 20.0], "overlap_agent_2_mean", PREDICTOR_SPECS),
        "pool_38_frontier_n8_ov2": evaluate_panel([r for r in pool_38 if r["overlap_agent_2_mean"] >= 55.0], "overlap_agent_2_mean", PREDICTOR_SPECS),
        "oct_ext_excl_qnext_n12": evaluate_panel(oct_12, "oct_agent_8_mean", PREDICTOR_SPECS),
        "oct_ext_top_half_n6": evaluate_panel(oct_12[:6], "oct_agent_8_mean", PREDICTOR_SPECS),
        # (d) Inside Mochi and Snowball
        "mochi_full23_all_n7": evaluate_panel(mochi_7, "agent_6_mean", marin_extra_specs),
        "mochi_full23_post_sft1_n6": evaluate_panel([r for r in mochi_7 if r["id"] != "mochi-sft-400407"], "agent_6_mean", marin_extra_specs),
        "mochi_rl5_n5": evaluate_panel([r for r in mochi_7 if r["id"] not in ("mochi-sft-400407", "mochi-sft2-404731")], "agent_6_mean", marin_extra_specs),
        "mochi_full23_top_half_n4": evaluate_panel(mochi_7[:4], "agent_6_mean", marin_extra_specs),
        "mochi_p4_all_n10": evaluate_panel(mochi_10, "ag6_p4", marin_extra_specs),
        "mochi_p4_post_sft1_n9": evaluate_panel([r for r in mochi_10 if r["id"] != "mochi-sft-400407"], "ag6_p4", marin_extra_specs),
        "mochi_p4_top_half_n5": evaluate_panel(mochi_10[:5], "ag6_p4", marin_extra_specs),
        "snowball_full23_all_n5": evaluate_panel(snowball_5, "agent_6_mean", marin_extra_specs),
        "snowball_full23_trained_n4": evaluate_panel([r for r in snowball_5 if r["agent_6_mean"] >= 14.0], "agent_6_mean", marin_extra_specs),
        "snowball_full23_top3_n3": evaluate_panel(snowball_5[:3], "agent_6_mean", marin_extra_specs),
        "snowball_all13_ag2": evaluate_panel(snowball_13, "snowball_agent2_mean", marin_extra_specs),
        "snowball_trained11_ag2": evaluate_panel(
            [r for r in snowball_13 if r["id"] not in ("snowball-0921-sft", "snowball-lean-100")],
            "snowball_agent2_mean",
            marin_extra_specs,
        ),
    }

    # Leave-weakest-k-out curves
    curves = {
        "dec_ext_n13": leave_weakest_k_out(
            dec_ext, "agent_6_mean", [("C10", -1), ("C10_plain", -1), ("gpqa", +1), ("supergpqa", +1), ("livecodebench", +1), ("paloma_macro_bpb", -1)], min_remaining=4
        ),
        "dec_25_n25": leave_weakest_k_out(
            dec_25, "agent_6_mean", [("C10", -1), ("C10_plain", -1), ("gpqa", +1), ("supergpqa", +1), ("livecodebench", +1), ("paloma_macro_bpb", -1)], min_remaining=5
        ),
        "pool_38_n38": leave_weakest_k_out(
            pool_38, "overlap_agent_2_mean", [("C10", -1), ("C10_plain", -1), ("gpqa", +1), ("paloma_macro_bpb", -1)], min_remaining=6
        ),
        "mochi_p4_n10": leave_weakest_k_out(
            mochi_10, "ag6_p4", [("p4_M0_c10_zbits", +1), ("p4_M2_margin_hardest_k6_byte", +1), ("p4_M5_margin_hardest_k16_byte", +1)], min_remaining=4
        ),
    }

    # Two-stage filter strategies (C10 / C10_plain gate -> benchmark ranker)
    two_stage = {
        "dec25_C10_gate50_then_GPQA": evaluate_two_stage_filter(dec_25, "agent_6_mean", "C10", -1, 0.52, "gpqa", +1),
        "dec25_C10_gate50_then_SuperGPQA": evaluate_two_stage_filter(dec_25, "agent_6_mean", "C10", -1, 0.52, "supergpqa", +1),
        "dec25_C10_gate50_then_LCB": evaluate_two_stage_filter(dec_25, "agent_6_mean", "C10", -1, 0.52, "livecodebench", +1),
        "dec25_C10_gate50_then_C12": evaluate_two_stage_filter(dec_25, "agent_6_mean", "C10", -1, 0.52, "C12", +1),
        "dec25_C10plain_gate50_then_GPQA": evaluate_two_stage_filter(dec_25, "agent_6_mean", "C10_plain", -1, 0.52, "gpqa", +1),
        "dec25_C10plain_gate50_then_SuperGPQA": evaluate_two_stage_filter(dec_25, "agent_6_mean", "C10_plain", -1, 0.52, "supergpqa", +1),
        "dec13_C10_gate62_then_GPQA": evaluate_two_stage_filter(dec_ext, "agent_6_mean", "C10", -1, 8 / 13, "gpqa", +1),
        "dec13_C10_gate62_then_SuperGPQA": evaluate_two_stage_filter(dec_ext, "agent_6_mean", "C10", -1, 8 / 13, "supergpqa", +1),
        "dec13_C10_gate62_then_LCB": evaluate_two_stage_filter(dec_ext, "agent_6_mean", "C10", -1, 8 / 13, "livecodebench", +1),
        "dec13_C10_gate62_then_C12": evaluate_two_stage_filter(dec_ext, "agent_6_mean", "C10", -1, 8 / 13, "C12", +1),
        "dec13_C10plain_gate62_then_GPQA": evaluate_two_stage_filter(dec_ext, "agent_6_mean", "C10_plain", -1, 8 / 13, "gpqa", +1),
        "pool38_C10_gate50_then_GPQA": evaluate_two_stage_filter(pool_38, "overlap_agent_2_mean", "C10", -1, 0.50, "gpqa", +1),
        "pool38_C10plain_gate50_then_GPQA": evaluate_two_stage_filter(pool_38, "overlap_agent_2_mean", "C10_plain", -1, 0.50, "gpqa", +1),
    }

    # Base-model Paloma analysis
    base_paloma = evaluate_base_paloma()

    # Exact strong-cluster tables (per-model values for transparent audit)
    dec_ext_table = [
        {
            "id": r["id"],
            "agent_6_mean": round(r["agent_6_mean"], 2),
            "all_23_mean": round(r["all_23_mean"], 2) if r.get("all_23_mean") is not None else None,
            "C10": round(r["C10"], 4) if r.get("C10") is not None else None,
            "C10_plain": round(r["C10_plain"], 4) if r.get("C10_plain") is not None else None,
            "C12": round(r["C12"], 4) if r.get("C12") is not None else None,
            "gpqa": round(r["gpqa"], 2) if r.get("gpqa") is not None else None,
            "supergpqa": round(r["supergpqa"], 2) if r.get("supergpqa") is not None else None,
            "livecodebench": round(r["livecodebench"], 2) if r.get("livecodebench") is not None else None,
            "paloma_macro_bpb": round(r["paloma_macro_bpb"], 4) if r.get("paloma_macro_bpb") is not None else None,
        }
        for r in dec_ext
    ]

    report = {
        "version": "topcluster_v1",
        "directive": "COORD-1745-USER-topcluster",
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
        "panels": panels,
        "leave_weakest_k_out": curves,
        "two_stage_filter": two_stage,
        "base_paloma": base_paloma,
        "dec_ext_table": dec_ext_table,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
