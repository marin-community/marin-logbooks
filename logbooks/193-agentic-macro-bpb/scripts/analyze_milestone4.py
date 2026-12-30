# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Milestone 4 analysis (#193):
  1) Benchmark baselines (GPQA-Diamond, SuperGPQA, LiveCodeBench, IFBench, plus October MMLU-Pro /
     MATH-500 / HumanEval+) across every cohort panel, plus C10 partial Spearman correlations
     controlling for SuperGPQA / GPQA / LCB / IFBench (10,000-resample bootstrap 95% CIs).
  2) October failure diagnosis:
     - (c) Compressed C10 spread vs unpaired & paired-question item noise (exact 2,000-resample
       paired-question bootstrap across all 13 October external models, plus October excl.
       oct-qwen3-next-80b harness failure).
     - (a) Native tool-call template rescoring (vs Step 2 generic XML wrapper) on the 4 misranked
       October models (k2-horizon-mova-36b, gemma-4-26b-a4b, gpt-oss-20b, glm-4.7-flash) +
       oct-qwen3.6-35b-a3b positive control.
     - (b) Native tool-call template + 256-token deterministic short-think budget before choice.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from scipy.stats import rankdata, spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_phase2_variants import FIVE_REAL_DOMAINS, select_candidate_positions, score_single_question_metric

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REPORT_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase2_step2_report.json"
DEFAULT_STEP2_S3 = "s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v2/scores_step2"
DEFAULT_DIAG_S3 = "s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v2/scores_m4_diag"
DEFAULT_OUT_S3 = "s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v2/milestone4_report.json"

DIAG_MODELS = (
    "oct-k2-horizon-mova-36b",
    "oct-gemma-4-26b-a4b",
    "oct-gpt-oss-20b",
    "oct-glm-4.7-flash",
    "oct-qwen3.6-35b-a3b",
)


def _batch_rank_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    rx = rankdata(X, axis=1)
    ry = rankdata(Y, axis=1)
    rx = rx - rx.mean(axis=1, keepdims=True)
    ry = ry - ry.mean(axis=1, keepdims=True)
    num = np.sum(rx * ry, axis=1)
    den = np.sqrt(np.sum(rx * rx, axis=1) * np.sum(ry * ry, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def boot_spearman(x: list[float], y: list[float], *, n_boot: int = 10_000, seed: int = 20261228) -> dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = len(xa)
    if n < 3 or np.std(xa) == 0 or np.std(ya) == 0:
        return {"n": n, "spearman": None, "ci95": [None, None]}
    pt = float(spearmanr(xa, ya).statistic)
    if n < 4:
        return {"n": n, "spearman": round(pt, 4), "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = _batch_rank_corr(xa[idx], ya[idx])
    vals = vals[~np.isnan(vals)]
    lo, hi = np.percentile(vals, [2.5, 97.5]) if len(vals) else (math.nan, math.nan)
    return {
        "n": n,
        "spearman": round(pt, 4),
        "ci95": [round(float(lo), 4) if not math.isnan(lo) else None, round(float(hi), 4) if not math.isnan(hi) else None],
    }


def partial_spearman_boot(
    x: list[float], y: list[float], z: list[float], *, n_boot: int = 10_000, seed: int = 20261228
) -> dict[str, Any]:
    """Partial Spearman correlation r(X, Y | Z) via rank-regression residuals with model bootstrap."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    za = np.asarray(z, dtype=np.float64)
    n = len(xa)
    if n < 5:
        return {"n": n, "r_partial": None, "ci95": [None, None], "rho_xz": None, "rho_yz": None}

    def _batch_partial(X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
        rx = rankdata(X, axis=1)
        ry = rankdata(Y, axis=1)
        rz = rankdata(Z, axis=1)
        rx = rx - rx.mean(axis=1, keepdims=True)
        ry = ry - ry.mean(axis=1, keepdims=True)
        rz = rz - rz.mean(axis=1, keepdims=True)
        zz = np.sum(rz * rz, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            bx = np.where(zz > 0, np.sum(rx * rz, axis=1, keepdims=True) / zz, 0.0)
            by = np.where(zz > 0, np.sum(ry * rz, axis=1, keepdims=True) / zz, 0.0)
            ex = rx - bx * rz
            ey = ry - by * rz
            num = np.sum(ex * ey, axis=1)
            den = np.sqrt(np.sum(ex * ex, axis=1) * np.sum(ey * ey, axis=1))
            return np.where((zz[:, 0] > 0) & (den > 1e-12), num / den, np.nan)

    pt = float(_batch_partial(xa[None, :], ya[None, :], za[None, :])[0])
    rho_xz = float(spearmanr(xa, za).statistic)
    rho_yz = float(spearmanr(ya, za).statistic)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = _batch_partial(xa[idx], ya[idx], za[idx])
    vals = vals[~np.isnan(vals)]
    lo, hi = np.percentile(vals, [2.5, 97.5]) if len(vals) else (math.nan, math.nan)
    return {
        "n": n,
        "r_partial": round(pt, 4) if not math.isnan(pt) else None,
        "ci95": [round(float(lo), 4) if not math.isnan(lo) else None, round(float(hi), 4) if not math.isnan(hi) else None],
        "rho_xz": round(rho_xz, 4) if not math.isnan(rho_xz) else None,
        "rho_yz": round(rho_yz, 4) if not math.isnan(rho_yz) else None,
    }


def get_feat(m: dict[str, Any], key: str) -> float | None:
    if key == "C10":
        return -float(m["metrics"]["C10_midlate_k6_hard_zbits"])
    if key == "C12":
        return float(m["metrics"]["C12_midlate_k16_winrate"])
    if key == "tb2_overlap":
        if m.get("december_scores") and m["december_scores"].get("tb2") is not None:
            return float(m["december_scores"]["tb2"])
        if m.get("october_scores") and m["october_scores"].get("tb2-recovery") is not None:
            return float(m["october_scores"]["tb2-recovery"])
        return None
    if key == "ot_tblite_overlap":
        if m.get("december_scores") and m["december_scores"].get("ot-tblite") is not None:
            return float(m["december_scores"]["ot-tblite"])
        if m.get("october_scores") and m["october_scores"].get("ot-tblite-recovery") is not None:
            return float(m["october_scores"]["ot-tblite-recovery"])
        return None
    if key == "ds1000_overlap":
        if m.get("december_scores") and m["december_scores"].get("ds-1000") is not None:
            return float(m["december_scores"]["ds-1000"])
        if m.get("october_scores") and m["october_scores"].get("ds-1000-local") is not None:
            return float(m["october_scores"]["ds-1000-local"])
        return None
    if m.get("december_scores") and m["december_scores"].get(key) is not None:
        return float(m["december_scores"][key])
    if m.get("october_scores") and m["october_scores"].get(key) is not None:
        return float(m["october_scores"][key])
    return None


def analyze_part1_baselines(models: list[dict[str, Any]]) -> dict[str, Any]:
    non_ref = [m for m in models if not m["is_reference_policy"]]
    marin12 = [m for m in non_ref if "december_full23" in m["cohorts"]]
    sb5 = [m for m in marin12 if m["family"] == "snowball"]
    mo7 = [m for m in marin12 if m["family"] == "mochi"]
    mo_rl = [m for m in mo7 if m["id"] not in ("mochi-sft-400407", "mochi-sft2-404731")]
    dec_ext = [m for m in non_ref if m.get("december_scores") is not None and "marin_step1" not in m["cohorts"]]
    dec_all = [m for m in non_ref if m.get("december_scores") is not None and ("december_full23" in m["cohorts"] or "marin_step1" not in m["cohorts"])]
    oct_ext = [m for m in non_ref if m.get("october_scores") is not None and "marin_step1" not in m["cohorts"]]
    oct_ext_no_qnext = [m for m in oct_ext if m["id"] != "oct-qwen3-next-80b"]
    oct_all = [m for m in non_ref if m.get("october_scores") is not None]
    oct_all_no_qnext = [m for m in oct_all if m["id"] != "oct-qwen3-next-80b"]
    pooled_ext = [m for m in non_ref if "marin_step1" not in m["cohorts"] and (m.get("december_scores") or m.get("october_scores"))]
    pooled_ext_no_qnext = [m for m in pooled_ext if m["id"] != "oct-qwen3-next-80b"]
    pooled_all = [m for m in non_ref if ("december_full23" in m["cohorts"] or ("marin_step1" not in m["cohorts"] and (m.get("december_scores") or m.get("october_scores"))))]

    dec_feats = ("C10", "C12", "gpqa-diamond", "supergpqa-2500", "livecodebench", "ifbench")
    oct_feats = ("C10", "C12", "gpqa-diamond", "mmlu-pro", "math500", "humanevalplus", "ifbench")
    ov_feats = ("C10", "C12", "gpqa-diamond", "ifbench")

    panel_specs = [
        ("marin_full23", marin12, "agent_6_mean", dec_feats, ("supergpqa-2500", "gpqa-diamond", "livecodebench", "ifbench")),
        ("snowball_full23", sb5, "agent_6_mean", dec_feats, ("supergpqa-2500", "gpqa-diamond", "livecodebench", "ifbench")),
        ("mochi_full23", mo7, "agent_6_mean", dec_feats, ("supergpqa-2500", "gpqa-diamond", "livecodebench", "ifbench")),
        ("mochi_rl", mo_rl, "agent_6_mean", dec_feats, ("supergpqa-2500", "gpqa-diamond", "livecodebench", "ifbench")),
        ("december_external", dec_ext, "agent_6_mean", dec_feats, ("supergpqa-2500", "gpqa-diamond", "livecodebench", "ifbench")),
        ("december_all_with_marin", dec_all, "agent_6_mean", dec_feats, ("supergpqa-2500", "gpqa-diamond", "livecodebench", "ifbench")),
        ("october_external", oct_ext, "oct_agent_8_mean", oct_feats, ("gpqa-diamond", "mmlu-pro", "math500", "ifbench")),
        ("october_external_excl_qwen3_next", oct_ext_no_qnext, "oct_agent_8_mean", oct_feats, ("gpqa-diamond", "mmlu-pro", "math500", "ifbench")),
        ("october_all", oct_all, "oct_agent_8_mean", oct_feats, ("gpqa-diamond", "mmlu-pro", "math500", "ifbench")),
        ("october_all_excl_qwen3_next", oct_all_no_qnext, "oct_agent_8_mean", oct_feats, ("gpqa-diamond", "mmlu-pro", "math500", "ifbench")),
        ("pooled_external_ot_tblite", pooled_ext, "ot_tblite_overlap", ov_feats, ("gpqa-diamond", "ifbench")),
        ("pooled_external_excl_qnext_ot_tblite", pooled_ext_no_qnext, "ot_tblite_overlap", ov_feats, ("gpqa-diamond", "ifbench")),
        ("pooled_external_tb2", pooled_ext, "tb2_overlap", ov_feats, ("gpqa-diamond", "ifbench")),
        ("pooled_external_excl_qnext_tb2", pooled_ext_no_qnext, "tb2_overlap", ov_feats, ("gpqa-diamond", "ifbench")),
        ("pooled_all_ot_tblite", pooled_all, "ot_tblite_overlap", ov_feats, ("gpqa-diamond", "ifbench")),
        ("pooled_all_tb2", pooled_all, "tb2_overlap", ov_feats, ("gpqa-diamond", "ifbench")),
    ]

    out: dict[str, Any] = {}
    for pname, rows, tgt, feats, ctrls in panel_specs:
        p_out: dict[str, Any] = {"target": tgt, "n_models": len(rows), "baselines": {}, "partial_c10": {}}
        for f in feats:
            sub = [m for m in rows if get_feat(m, f) is not None and get_feat(m, tgt) is not None]
            p_out["baselines"][f] = boot_spearman([get_feat(m, f) for m in sub], [get_feat(m, tgt) for m in sub])
        for c in ctrls:
            sub = [m for m in rows if get_feat(m, "C10") is not None and get_feat(m, tgt) is not None and get_feat(m, c) is not None]
            p_out["partial_c10"][c] = partial_spearman_boot(
                [get_feat(m, "C10") for m in sub],
                [get_feat(m, tgt) for m in sub],
                [get_feat(m, c) for m in sub],
            )
        out[pname] = p_out
    return out


def compute_c10_per_question(doc: dict[str, Any]) -> dict[str, tuple[str, float]]:
    """Return {question_id: (domain, c10_zbits_val)} for a standard Step 2 score doc."""
    out: dict[str, tuple[str, float]] = {}
    for q in doc["questions"]:
        d = q["domain"]
        if d not in FIVE_REAL_DOMAINS:
            continue
        if not q.get("is_decisive", True) or q.get("turn_third") not in ("mid", "late"):
            continue
        scored_idxs = q["scored_indices"]
        gold_idx = int(q["gold_index"])
        if gold_idx not in scored_idxs:
            continue
        gold_pos = scored_idxs.index(gold_idx)
        pos = select_candidate_positions(q["choice_tiers"], q["choice_tier_ranks"], gold_pos, pool_recipe="hard_only", k=6)
        lls = np.asarray([q["choice_lls"][i] for i in pos], dtype=np.float64)
        cbytes = np.asarray([q["choice_bytes"][i] for i in pos], dtype=np.float64)
        gold_local = pos.index(gold_pos)
        val = score_single_question_metric(lls, cbytes, gold_local, metric="zbits_norm")
        out[q["question_id"]] = (d, float(val))
    return out


def analyze_october_noise(models: list[dict[str, Any]], step2_s3: str) -> dict[str, Any]:
    """Hypothesis (c): compressed October C10 spread vs unpaired & paired-question item noise."""
    oct_ext = [m for m in models if m.get("october_scores") is not None and "marin_step1" not in m["cohorts"]]
    q_scores: dict[str, dict[str, tuple[str, float]]] = {}
    for m in oct_ext:
        sp = StoragePath(prefix_join(step2_s3, f"{m['id']}.json"))
        if sp.exists():
            q_scores[m["id"]] = compute_c10_per_question(json.loads(sp.read_text()))

    common_qids = sorted(set.intersection(*(set(v.keys()) for v in q_scores.values())))
    by_dom_qids: dict[str, list[str]] = collections.defaultdict(list)
    for qid in common_qids:
        dom = next(iter(q_scores.values()))[qid][0]
        by_dom_qids[dom].append(qid)

    mids = [m["id"] for m in oct_ext]
    ag8 = np.array([m["october_scores"]["oct_agent_8_mean"] for m in oct_ext], dtype=np.float64)
    c10_vals = np.array([m["metrics"]["C10_midlate_k6_hard_zbits"] for m in oct_ext], dtype=np.float64)
    unpaired_sds = np.array([m["item_sds"]["C10_midlate_k6_hard_zbits"] for m in oct_ext], dtype=np.float64)

    # Spread stats: all 13, excl. bottom 2 (ling-lite/trinity-mini), and middle 9 (2.73-2.87)
    middle9_mask = (c10_vals >= 2.72) & (c10_vals <= 2.88)
    non_bottom_mask = ~np.isin(mids, ["oct-ling-lite-1.5", "oct-trinity-mini"])

    # Build (n_models, n_q) matrix per domain for exact paired-question bootstrap (2,000 resamples).
    rng = np.random.default_rng(20261228)
    n_boot = 2000
    n_m = len(mids)
    boot_macro = np.zeros((n_boot, n_m), dtype=np.float64)
    for dom in FIVE_REAL_DOMAINS:
        qids = by_dom_qids[dom]
        mat = np.array([[q_scores[mid][qid][1] for qid in qids] for mid in mids], dtype=np.float64)  # (n_m, n_q)
        idx = rng.integers(0, len(qids), size=(n_boot, len(qids)))
        # (n_boot, n_m) mean over resampled questions
        dom_means = np.mean(mat[:, idx], axis=2).T
        boot_macro += dom_means / len(FIVE_REAL_DOMAINS)

    # Paired-question bootstrap uncertainty on October rho (all 13 and excl. qwen3-next 12)
    rho_13_boot = _batch_rank_corr(-boot_macro, np.broadcast_to(ag8[None, :], boot_macro.shape))
    no_qnext_mask = np.array([mid != "oct-qwen3-next-80b" for mid in mids])
    rho_12_boot = _batch_rank_corr(-boot_macro[:, no_qnext_mask], np.broadcast_to(ag8[no_qnext_mask][None, :], (n_boot, int(no_qnext_mask.sum()))))

    # Pairwise paired-question z-scores among the 5 diagnostic models + kolibri-1
    focus_ids = [
        "oct-kolibri-1",
        "oct-glm-4.7-flash",
        "oct-gpt-oss-20b",
        "oct-qwen3.6-35b-a3b",
        "oct-k2-horizon-mova-36b",
        "oct-gemma-4-26b-a4b",
    ]
    pairwise = []
    for i in range(len(focus_ids)):
        for j in range(i + 1, len(focus_ids)):
            a, b = focus_ids[i], focus_ids[j]
            ia, ib = mids.index(a), mids.index(b)
            diff_pt = float(c10_vals[ia] - c10_vals[ib])  # negative means a is better (lower C10)
            diff_boot = boot_macro[:, ia] - boot_macro[:, ib]
            paired_se = float(np.std(diff_boot, ddof=1))
            unpaired_se = float(math.sqrt(unpaired_sds[ia] ** 2 + unpaired_sds[ib] ** 2))
            pairwise.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "c10_a": round(float(c10_vals[ia]), 4),
                    "c10_b": round(float(c10_vals[ib]), 4),
                    "delta_a_minus_b": round(diff_pt, 4),
                    "paired_se": round(paired_se, 4),
                    "unpaired_se": round(unpaired_se, 4),
                    "paired_z": round(diff_pt / paired_se, 2) if paired_se > 0 else None,
                    "p_a_better_than_b": round(float(np.mean(diff_boot < 0)), 4),
                }
            )

    return {
        "n_common_questions": len(common_qids),
        "spread_vs_item_sd": {
            "all_13": {
                "std_c10": round(float(np.std(c10_vals, ddof=1)), 4),
                "mean_unpaired_item_sd": round(float(np.mean(unpaired_sds)), 4),
                "unpaired_iSNR": round(float(np.std(c10_vals, ddof=1) / np.mean(unpaired_sds)), 2),
                "median_paired_se_focus": round(float(np.median([p["paired_se"] for p in pairwise])), 4),
            },
            "non_bottom_11": {
                "std_c10": round(float(np.std(c10_vals[non_bottom_mask], ddof=1)), 4),
                "unpaired_iSNR": round(float(np.std(c10_vals[non_bottom_mask], ddof=1) / np.mean(unpaired_sds[non_bottom_mask])), 2),
            },
            "compressed_middle_9_273_287": {
                "n": int(middle9_mask.sum()),
                "models": [mids[i] for i in range(n_m) if middle9_mask[i]],
                "std_c10": round(float(np.std(c10_vals[middle9_mask], ddof=1)), 4),
                "unpaired_iSNR": round(float(np.std(c10_vals[middle9_mask], ddof=1) / np.mean(unpaired_sds[middle9_mask])), 2),
            },
        },
        "paired_item_bootstrap_rho": {
            "oct_13_item_ci95": [round(float(np.percentile(rho_13_boot, 2.5)), 4), round(float(np.percentile(rho_13_boot, 97.5)), 4)],
            "oct_13_item_sd": round(float(np.std(rho_13_boot, ddof=1)), 4),
            "oct_12_no_qnext_item_ci95": [round(float(np.percentile(rho_12_boot, 2.5)), 4), round(float(np.percentile(rho_12_boot, 97.5)), 4)],
            "oct_12_no_qnext_item_sd": round(float(np.std(rho_12_boot, ddof=1)), 4),
        },
        "pairwise_focus": pairwise,
    }


def eval_diag_doc(doc: dict[str, Any], mode: str, *, use_native_bytes: bool) -> dict[str, Any]:
    """Evaluate C10 zbits_norm and acc_norm on a Milestone 4 diagnostic doc."""
    by_dom_z: dict[str, list[float]] = collections.defaultdict(list)
    by_dom_acc: dict[str, list[float]] = collections.defaultdict(list)
    n_used_thought = 0
    thought_chars = []
    for q in doc["questions"]:
        d = q["domain"]
        if d not in FIVE_REAL_DOMAINS:
            continue
        gold_pos = q["scored_indices"].index(int(q["gold_index"]))
        blk = q[mode]
        lls = blk["choice_lls"]
        cbytes = blk["native_bytes"] if use_native_bytes else q["choice_bytes"]
        if mode == "native_short_think":
            if blk.get("used_thought"):
                n_used_thought += 1
            thought_chars.append(int(blk.get("thought_chars") or 0))
        by_dom_z[d].append(
            score_single_question_metric(
                np.asarray(lls, dtype=np.float64), np.asarray(cbytes, dtype=np.float64), gold_pos, metric="zbits_norm"
            )
        )
        by_dom_acc[d].append(
            score_single_question_metric(
                np.asarray(lls, dtype=np.float64), np.asarray(cbytes, dtype=np.float64), gold_pos, metric="acc_norm"
            )
        )
    dom_z = {d: round(float(np.mean(vs)), 5) for d, vs in by_dom_z.items() if vs}
    dom_acc = {d: round(float(np.mean(vs)), 5) for d, vs in by_dom_acc.items() if vs}
    macro_z = float(np.mean([dom_z[d] for d in FIVE_REAL_DOMAINS if d in dom_z]))
    macro_acc = float(np.mean([dom_acc[d] for d in FIVE_REAL_DOMAINS if d in dom_acc]))
    res: dict[str, Any] = {
        "c10_zbits": round(macro_z, 5),
        "c10_acc_norm": round(macro_acc, 5),
        "by_domain_zbits": dom_z,
        "by_domain_acc_norm": dom_acc,
        "n_questions": sum(len(v) for v in by_dom_z.values()),
    }
    if mode == "native_short_think":
        res["n_used_thought"] = n_used_thought
        res["mean_thought_chars"] = round(float(np.mean(thought_chars)), 1) if thought_chars else 0.0
    return res


def analyze_native_diag(models: list[dict[str, Any]], diag_s3: str) -> dict[str, Any]:
    by_id = {m["id"]: m for m in models}
    oct_ext = [m for m in models if m.get("october_scores") is not None and "marin_step1" not in m["cohorts"]]
    diag_results: dict[str, Any] = {}
    for mid in DIAG_MODELS:
        sp = StoragePath(prefix_join(diag_s3, f"{mid}.json"))
        if not sp.exists():
            continue
        doc = json.loads(sp.read_text())
        m = by_id[mid]
        public_native_capability = {
            k: v for k, v in doc["native_capability"].items() if not k.startswith("sample_tail")
        }
        diag_results[mid] = {
            "oct_agent_8_mean": m["october_scores"]["oct_agent_8_mean"],
            "gpqa_diamond": m["october_scores"]["gpqa-diamond"],
            "step2_xml_c10": m["metrics"]["C10_midlate_k6_hard_zbits"],
            "step2_xml_by_domain": m["metrics_by_domain"]["C10_midlate_k6_hard_zbits"],
            "native_capability": public_native_capability,
            "timing": doc["timing"],
            "n_scored": doc["n_scored"],
            "n_failed": doc["n_failed"],
            "native_nothink_canonbytes": eval_diag_doc(doc, "native_nothink", use_native_bytes=False),
            "native_nothink_nativebytes": eval_diag_doc(doc, "native_nothink", use_native_bytes=True),
            "native_short_think_canonbytes": eval_diag_doc(doc, "native_short_think", use_native_bytes=False),
            "native_short_think_nativebytes": eval_diag_doc(doc, "native_short_think", use_native_bytes=True),
        }

    # Evaluate 5-model rank correlation and substituted 13-model / 12-model October rho for each variant.
    summary_corrs: dict[str, Any] = {}
    present = [mid for mid in DIAG_MODELS if mid in diag_results]
    if len(present) >= 4:
        y5 = [diag_results[mid]["oct_agent_8_mean"] for mid in present]
        for label, getter in [
            ("step2_xml", lambda r: -r["step2_xml_c10"]),
            ("native_nothink_canonbytes", lambda r: -r["native_nothink_canonbytes"]["c10_zbits"]),
            ("native_nothink_nativebytes", lambda r: -r["native_nothink_nativebytes"]["c10_zbits"]),
            ("native_short_think_canonbytes", lambda r: -r["native_short_think_canonbytes"]["c10_zbits"]),
            ("native_short_think_nativebytes", lambda r: -r["native_short_think_nativebytes"]["c10_zbits"]),
            ("native_nothink_acc_norm", lambda r: r["native_nothink_nativebytes"]["c10_acc_norm"]),
            ("native_short_think_acc_norm", lambda r: r["native_short_think_nativebytes"]["c10_acc_norm"]),
        ]:
            x5 = [getter(diag_results[mid]) for mid in present]
            # Also compute 13-model and 12-model (excl qwen3-next) October rho when substituting these models
            x13, y13 = [], []
            x12, y12 = [], []
            for m in oct_ext:
                mid = m["id"]
                if "acc_norm" in label:
                    continue
                val = getter(diag_results[mid]) if mid in diag_results else -m["metrics"]["C10_midlate_k6_hard_zbits"]
                x13.append(val)
                y13.append(m["october_scores"]["oct_agent_8_mean"])
                if mid != "oct-qwen3-next-80b":
                    x12.append(val)
                    y12.append(m["october_scores"]["oct_agent_8_mean"])
            entry: dict[str, Any] = {"rho_diag5": boot_spearman(x5, y5)}
            if x13:
                entry["rho_oct13_substituted"] = boot_spearman(x13, y13)
                entry["rho_oct12_no_qnext_substituted"] = boot_spearman(x12, y12)
            summary_corrs[label] = entry

    return {"n_diag_models_loaded": len(diag_results), "models": diag_results, "correlations": summary_corrs}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 4 baselines, partial correlations, and October diagnostics.")
    parser.add_argument("--report-json", default=str(DEFAULT_REPORT_JSON))
    parser.add_argument("--step2-s3", default=DEFAULT_STEP2_S3)
    parser.add_argument("--diag-s3", default=DEFAULT_DIAG_S3)
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    args = parser.parse_args()

    configure_coreweave_s3()
    report = json.loads(Path(args.report_json).read_text())
    models = report["models"]

    out = {
        "part1_baselines_and_partials": analyze_part1_baselines(models),
        "part2c_october_noise": analyze_october_noise(models, args.step2_s3),
        "part2ab_native_and_short_think": analyze_native_diag(models, args.diag_s3),
    }
    StoragePath(args.out_s3).write_text(json.dumps(out, indent=2))
    print("=== MILESTONE 4 REPORT ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
