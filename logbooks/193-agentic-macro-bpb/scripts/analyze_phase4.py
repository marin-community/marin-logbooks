# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Phase 4 analysis for #193 (COORD-1820): Resolving close RL checkpoints.

Computes:
  - Step 1: Paired C10 delta vs paired SE vs paired December Agent-6 eval resolution & GPU-hours
            (MDD_80% in Ag6 pp, GPU-hr for 1pp/2pp, Fisher information per GPU-hour).
  - Fix 2a: Zero-GPU-cost paired continuous log-prob margins (M0..M9) on existing v2 + held-out big-mochi-rl.
  - Fix 2b: Strictly held-out IRT discriminative item selection & Fisher weighting
            (Snowball->Mochi cross-family, Mochi->big-mochi-rl, leave-one-arm-out CV, + repeat null control).
  - Fix 2c: Analytical power curve N_80%(Delta_pp) AND empirical ~4x bigger bank (`v4_bigbank`) SE scaling.
  - Fix 2d: On-policy Mochi RL context bank (`v4_onpolicy`: choice + GRPO pass-vs-fail group contrast).
"""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import gzip
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from scipy.special import logsumexp
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_phase2_variants import FIVE_REAL_DOMAINS, score_single_question_metric, select_candidate_positions

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.analyze_phase4")

REPO_ROOT = Path(__file__).resolve().parents[3]
DEC_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/december_scores.json"
PREREG_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase4_preregistration.json"
LOCAL_DEC_EVAL_PAIRED = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase4_december_eval_paired.json"

LOG2_E = 1.0 / math.log(2.0)
Z_80_POWER = 2.80158  # z_{0.975} + z_{0.80} for two-sided alpha=0.05, 80% power

VARIANT_SPECS_2A: list[dict[str, Any]] = [
    {"id": "M0_c10_zbits", "k": 6, "pool": "hard_only", "turns": ("mid", "late"), "kind": "neg_zbits"},
    {"id": "M1_margin_hardest_k6_raw", "k": 6, "pool": "hard_only", "turns": ("mid", "late"), "kind": "margin_raw"},
    {"id": "M2_margin_hardest_k6_byte", "k": 6, "pool": "hard_only", "turns": ("mid", "late"), "kind": "margin_byte"},
    {"id": "M3_margin_hardest_k6_zscore", "k": 6, "pool": "hard_only", "turns": ("mid", "late"), "kind": "margin_z"},
    {"id": "M4_lse_margin_k6_byte", "k": 6, "pool": "hard_only", "turns": ("mid", "late"), "kind": "lse_margin_byte"},
    {"id": "M5_margin_hardest_k16_byte", "k": 16, "pool": "all", "turns": ("mid", "late"), "kind": "margin_byte"},
    {"id": "M6_zbits_k16", "k": 16, "pool": "all", "turns": ("mid", "late"), "kind": "neg_zbits"},
    {"id": "M7_acc_k6", "k": 6, "pool": "hard_only", "turns": ("mid", "late"), "kind": "acc_norm"},
    {"id": "M8_margin_allsteps_1500", "k": 6, "pool": "hard_only", "turns": ("early", "mid", "late"), "kind": "margin_byte"},
    {"id": "M9_zbits_allsteps_1500", "k": 6, "pool": "hard_only", "turns": ("early", "mid", "late"), "kind": "neg_zbits"},
]


def compute_item_metric(lls: np.ndarray, nbytes: np.ndarray, gold_local_idx: int, kind: str) -> float:
    """Compute sign-aligned (higher = better) per-question metric."""
    norm_s = lls / np.maximum(nbytes, 1.0)
    if kind == "neg_zbits":
        return -float(score_single_question_metric(lls, nbytes, gold_local_idx, "zbits_norm"))
    if kind == "acc_norm":
        return float(score_single_question_metric(lls, nbytes, gold_local_idx, "acc_norm"))
    if kind == "margin_raw":
        g = float(lls[gold_local_idx])
        best_other = float(np.max(np.delete(lls, gold_local_idx)))
        return g - best_other
    if kind == "margin_byte":
        g = float(norm_s[gold_local_idx])
        best_other = float(np.max(np.delete(norm_s, gold_local_idx)))
        return (g - best_other) * LOG2_E
    if kind == "margin_z":
        return float(score_single_question_metric(lls, nbytes, gold_local_idx, "zmargin_norm"))
    if kind == "lse_margin_byte":
        g = float(norm_s[gold_local_idx])
        others = np.delete(norm_s, gold_local_idx)
        return (g - float(logsumexp(others))) * LOG2_E
    raise ValueError(f"Unknown metric kind {kind!r}")


def extract_v2_item_scores(
    doc: dict[str, Any],
    spec: dict[str, Any],
    *,
    domains: tuple[str, ...] = FIVE_REAL_DOMAINS,
) -> dict[str, dict[str, tuple[float, str]]]:
    """Return {domain: {question_id: (score, pool_task_key)}} for one v2 score doc and variant spec."""
    out: dict[str, dict[str, tuple[float, str]]] = {d: {} for d in domains}
    allowed_turns = set(spec["turns"])
    for q in doc["questions"]:
        d = q["domain"]
        if d not in out:
            continue
        if not q.get("is_decisive", True):
            continue
        if q.get("turn_third") not in allowed_turns:
            continue
        orig_idxs = q["scored_indices"]
        gold_orig = int(q["gold_index"])
        if gold_orig not in orig_idxs:
            continue
        gold_pos = orig_idxs.index(gold_orig)
        sel = select_candidate_positions(
            q["choice_tiers"],
            q["choice_tier_ranks"],
            gold_pos,
            pool_recipe=spec["pool"],
            k=spec["k"],
        )
        if len(sel) < 2 or gold_pos not in sel:
            continue
        lls = np.asarray([q["choice_lls"][i] for i in sel], dtype=np.float64)
        nb = np.asarray([q["choice_bytes"][i] for i in sel], dtype=np.float64)
        val = compute_item_metric(lls, nb, sel.index(gold_pos), spec["kind"])
        out[d][q["question_id"]] = (val, str(q.get("pool_task_key") or q["question_id"]))
    return out


def extract_bank_item_scores(
    doc: dict[str, Any],
    kind: str,
    *,
    domains: tuple[str, ...] | None = None,
) -> dict[str, dict[str, tuple[float, str]]]:
    """Extract per-domain item scores for a Phase 4 bank (v4_bigbank or v4_onpolicy)."""
    out: dict[str, dict[str, tuple[float, str]]] = defaultdict(dict)
    for q in doc["questions"]:
        d = q["domain"]
        if domains is not None and d not in domains:
            continue
        lls = np.asarray(q["choice_lls"], dtype=np.float64)
        nb = np.asarray(q["choice_bytes"], dtype=np.float64)
        g_idx = int(q["gold_index"])
        if len(lls) < 2 or not (0 <= g_idx < len(lls)):
            continue
        val = compute_item_metric(lls, nb, g_idx, kind)
        out[d][q["question_id"]] = (val, str(q.get("pool_task_key") or q["question_id"]))
    return dict(out)


def macro_score_from_items(
    items: dict[str, dict[str, tuple[float, str]]],
    weights: dict[str, dict[str, float]] | None = None,
) -> float:
    dom_vals = []
    for d, qmap in sorted(items.items()):
        if not qmap:
            continue
        if weights is None:
            dom_vals.append(float(np.mean([v[0] for v in qmap.values()])))
        else:
            wmap = weights.get(d) or {}
            num = 0.0
            den = 0.0
            for qid, (v, _) in qmap.items():
                w = float(wmap.get(qid, 0.0))
                if w > 0.0:
                    num += w * v
                    den += w
            if den > 0.0:
                dom_vals.append(num / den)
    return float(np.mean(dom_vals)) if dom_vals else float("nan")


def paired_macro_stats(
    items_a: dict[str, dict[str, tuple[float, str]]],
    items_b: dict[str, dict[str, tuple[float, str]]],
    *,
    weights: dict[str, dict[str, float]] | None = None,
    n_boot: int = 10_000,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Compute exact paired delta, analytical item-level and task-clustered SE, unpaired SE, and bootstrap CI."""
    rng = np.random.default_rng(seed)
    domains = sorted(set(items_a.keys()) & set(items_b.keys()))
    dom_deltas: list[float] = []
    var_item_sum = 0.0
    var_cluster_sum = 0.0
    var_unpaired_sum = 0.0
    boot_dom_deltas: list[np.ndarray] = []
    n_items_total = 0
    n_clusters_total = 0
    used_domains = 0

    for d in domains:
        ma = items_a[d]
        mb = items_b[d]
        common = sorted(set(ma.keys()) & set(mb.keys()))
        if weights is not None:
            wmap = weights.get(d) or {}
            common = [qid for qid in common if float(wmap.get(qid, 0.0)) > 0.0]
        if len(common) < 2:
            continue
        va = np.array([ma[q][0] for q in common], dtype=np.float64)
        vb = np.array([mb[q][0] for q in common], dtype=np.float64)
        diff = vb - va
        if weights is not None:
            wmap = weights[d]
            w = np.array([float(wmap[q]) for q in common], dtype=np.float64)
            w = w / np.sum(w)
            delta_d = float(np.sum(w * diff))
            # Kish / Hajek variance of weighted mean
            eff_n = 1.0 / float(np.sum(w * w))
            var_item_d = float(np.sum((w**2) * ((diff - delta_d) ** 2))) * (eff_n / max(eff_n - 1.0, 1.0))
            mean_a = float(np.sum(w * va))
            mean_b = float(np.sum(w * vb))
            var_unp_d = (
                float(np.sum((w**2) * ((va - mean_a) ** 2)))
                + float(np.sum((w**2) * ((vb - mean_b) ** 2)))
            ) * (eff_n / max(eff_n - 1.0, 1.0))
            # Cluster by pool_task_key
            cl_w: dict[str, float] = defaultdict(float)
            cl_wd: dict[str, float] = defaultdict(float)
            for q, wi, di in zip(common, w, diff, strict=True):
                tk = ma[q][1]
                cl_w[tk] += float(wi)
                cl_wd[tk] += float(wi * di)
            cl_keys = sorted(cl_w.keys())
            if len(cl_keys) >= 2:
                cl_resid = np.array([cl_wd[k] - cl_w[k] * delta_d for k in cl_keys], dtype=np.float64)
                var_cl_d = float(np.sum(cl_resid**2)) * (len(cl_keys) / (len(cl_keys) - 1.0))
            else:
                var_cl_d = var_item_d
            # Bootstrap over items with normalized weights
            idx = rng.integers(0, len(common), size=(n_boot, len(common)))
            bw = w[idx]
            bd = np.sum(bw * diff[idx], axis=1) / np.sum(bw, axis=1)
        else:
            delta_d = float(np.mean(diff))
            var_item_d = float(np.var(diff, ddof=1) / len(diff))
            var_unp_d = float(np.var(va, ddof=1) / len(va) + np.var(vb, ddof=1) / len(vb))
            # Cluster-robust variance for the exact question-weighted domain mean (w_i = 1 / N)
            # so unequal task sizes (e.g. terminal 640 Qs / 174 tasks) do not alter the estimator.
            n_q = float(len(common))
            cl_resid_sum: dict[str, float] = defaultdict(float)
            for q, di in zip(common, diff, strict=True):
                cl_resid_sum[ma[q][1]] += (float(di) - delta_d) / n_q
            cl_keys = sorted(cl_resid_sum.keys())
            if len(cl_keys) >= 2:
                cl_resid = np.array([cl_resid_sum[k] for k in cl_keys], dtype=np.float64)
                var_cl_d = float(np.sum(cl_resid**2)) * (len(cl_keys) / (len(cl_keys) - 1.0))
            else:
                var_cl_d = var_item_d
            idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
            bd = np.mean(diff[idx], axis=1)

        dom_deltas.append(delta_d)
        var_item_sum += var_item_d
        var_cluster_sum += var_cl_d
        var_unpaired_sum += var_unp_d
        boot_dom_deltas.append(bd)
        n_items_total += len(common)
        n_clusters_total += len(cl_keys)
        used_domains += 1

    if used_domains == 0:
        return {"n_items": 0, "delta": None}

    delta = float(np.mean(dom_deltas))
    se_item = math.sqrt(var_item_sum) / used_domains
    se_cluster = math.sqrt(var_cluster_sum) / used_domains
    se_unpaired = math.sqrt(var_unpaired_sum) / used_domains
    boot_macro = np.mean(np.stack(boot_dom_deltas, axis=0), axis=0)
    se_boot = float(np.std(boot_macro, ddof=1))
    lo, hi = np.percentile(boot_macro, [2.5, 97.5])
    p_pos = float(np.mean(boot_macro > 0.0))

    return {
        "n_domains": used_domains,
        "n_items": n_items_total,
        "n_task_clusters": n_clusters_total,
        "delta": round(delta, 6),
        "paired_se": round(se_item, 6),
        "paired_se_clustered": round(se_cluster, 6),
        "paired_se_boot": round(se_boot, 6),
        "unpaired_se": round(se_unpaired, 6),
        "variance_reduction": round(se_unpaired / se_item, 3) if se_item > 1e-12 else None,
        "paired_z": round(delta / se_item, 3) if se_item > 1e-12 else None,
        "paired_z_clustered": round(delta / se_cluster, 3) if se_cluster > 1e-12 else None,
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "p_b_gt_a": round(p_pos, 4),
    }


def fit_slope_per_pp(
    ckpts: list[str],
    scores: dict[str, float],
    ag6_pct: dict[str, float],
) -> dict[str, Any]:
    xs = []
    ys = []
    for c in ckpts:
        if c in scores and c in ag6_pct and not math.isnan(scores[c]):
            xs.append(ag6_pct[c])
            ys.append(scores[c])
    if len(xs) < 3:
        return {"n": len(xs), "slope_per_pp": None, "r2": None, "spearman_rho": None}
    x = np.array(xs, dtype=np.float64)
    y = np.array(ys, dtype=np.float64)
    vx = float(np.var(x, ddof=1))
    if vx <= 1e-12:
        return {"n": len(xs), "slope_per_pp": None, "r2": None, "spearman_rho": None}
    slope = float(np.cov(x, y, ddof=1)[0, 1] / vx)
    intercept = float(np.mean(y) - slope * np.mean(x))
    yhat = intercept + slope * x
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    rho = float(spearmanr(x, y)[0]) if np.std(y) > 1e-12 else float("nan")
    return {
        "n": len(xs),
        "slope_per_pp": round(slope, 6),
        "r2": round(r2, 4),
        "spearman_rho": round(rho, 4) if not math.isnan(rho) else None,
    }


def fit_irt_weights(
    fit_ckpts: list[str],
    ckpt_items: dict[str, dict[str, dict[str, tuple[float, str]]]],
    ag6_pct: dict[str, float],
) -> dict[str, dict[str, dict[str, float]]]:
    """Fit 4 pre-registered IRT selectors strictly on fit_ckpts (within each domain)."""
    valid_ckpts = [c for c in fit_ckpts if c in ckpt_items and c in ag6_pct]
    if len(valid_ckpts) < 3:
        return {}
    x = np.array([ag6_pct[c] for c in valid_ckpts], dtype=np.float64)
    x_c = x - np.mean(x)
    var_x = float(np.sum(x_c**2))
    if var_x <= 1e-12:
        return {}

    domains = sorted(set.intersection(*(set(ckpt_items[c].keys()) for c in valid_ckpts)))
    selectors: dict[str, dict[str, dict[str, float]]] = {
        "IRT_slope_top50": {d: {} for d in domains},
        "IRT_slope_top25": {d: {} for d in domains},
        "IRT_fisher_weighted": {d: {} for d in domains},
        "Magnitude_top25_ablation": {d: {} for d in domains},
    }

    for d in domains:
        common_qids = sorted(set.intersection(*(set(ckpt_items[c][d].keys()) for c in valid_ckpts)))
        if len(common_qids) < 4:
            continue
        slopes: dict[str, float] = {}
        resid_vars: dict[str, float] = {}
        stds: dict[str, float] = {}
        for qid in common_qids:
            y = np.array([ckpt_items[c][d][qid][0] for c in valid_ckpts], dtype=np.float64)
            y_c = y - np.mean(y)
            a_i = float(np.sum(x_c * y_c) / var_x)
            resid = y_c - a_i * x_c
            r_var = float(np.mean(resid**2))
            slopes[qid] = a_i
            resid_vars[qid] = r_var
            stds[qid] = float(np.std(y, ddof=1))

        med_rvar = float(np.median(list(resid_vars.values())))
        n_q = len(common_qids)
        ranked_slope = sorted(common_qids, key=lambda q: slopes[q], reverse=True)
        ranked_mag = sorted(common_qids, key=lambda q: stds[q], reverse=True)

        k50 = max(2, int(round(0.50 * n_q)))
        k25 = max(2, int(round(0.25 * n_q)))

        for q in ranked_slope[:k50]:
            if slopes[q] > 0:
                selectors["IRT_slope_top50"][d][q] = 1.0
        if len(selectors["IRT_slope_top50"][d]) < 2:
            for q in ranked_slope[:k50]:
                selectors["IRT_slope_top50"][d][q] = 1.0

        for q in ranked_slope[:k25]:
            if slopes[q] > 0:
                selectors["IRT_slope_top25"][d][q] = 1.0
        if len(selectors["IRT_slope_top25"][d]) < 2:
            for q in ranked_slope[:k25]:
                selectors["IRT_slope_top25"][d][q] = 1.0

        for q in common_qids:
            w = max(0.0, slopes[q]) / (resid_vars[q] + max(med_rvar, 1e-9))
            if w > 0:
                selectors["IRT_fisher_weighted"][d][q] = w

        for q in ranked_mag[:k25]:
            selectors["Magnitude_top25_ablation"][d][q] = 1.0

    return selectors


def load_json_if_exists(path: str) -> dict[str, Any] | None:
    sp = StoragePath(path)
    if not sp.exists():
        return None
    return json.loads(sp.read_text())


def summarize_pair_group(
    pairs: list[list[str]],
    ckpt_items: dict[str, dict[str, dict[str, tuple[float, str]]]],
    ag6_paired_lookup: dict[tuple[str, str], dict[str, Any]],
    slope_per_pp: float | None,
    *,
    weights: dict[str, dict[str, float]] | None = None,
    gpu_hours_pair: float | None = None,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    rows = []
    mdds = []
    z2s = []
    sign_matches = 0
    sign_total = 0
    sign_matches_gt1pp = 0
    sign_total_gt1pp = 0
    for a, b in pairs:
        if a not in ckpt_items or b not in ckpt_items:
            continue
        st = paired_macro_stats(ckpt_items[a], ckpt_items[b], weights=weights, n_boot=n_boot)
        ev = ag6_paired_lookup.get((a, b))
        mdd_pp = None
        if slope_per_pp and abs(slope_per_pp) > 1e-9 and st.get("paired_se") is not None:
            mdd_pp = round(Z_80_POWER * st["paired_se"] / abs(slope_per_pp), 4)
            mdds.append(mdd_pp)
        if st.get("paired_z") is not None:
            z2s.append(st["paired_z"] ** 2)
        ag6_d = ev.get("delta_ag6_pp") if ev else None
        if ag6_d is not None and st.get("delta") is not None and abs(ag6_d) > 1e-6:
            ok = (ag6_d > 0 and st["delta"] > 0) or (ag6_d < 0 and st["delta"] < 0)
            sign_total += 1
            if ok:
                sign_matches += 1
            if abs(ag6_d) >= 1.0:
                sign_total_gt1pp += 1
                if ok:
                    sign_matches_gt1pp += 1
        rows.append(
            {
                "a": a,
                "b": b,
                **st,
                "mdd_80pct_pp": mdd_pp,
                "ag6_delta_pp": ag6_d,
                "ag6_paired_se_pp": ev.get("paired_se_pp") if ev else None,
                "ag6_paired_z": ev.get("paired_z") if ev else None,
                "ag6_mdd_80pct_pp": ev.get("mdd_80pct_pp") if ev else None,
            }
        )
    med_mdd = round(float(np.median(mdds)), 4) if mdds else None
    mean_z2 = float(np.mean(z2s)) if z2s else None
    fisher_per_gpu_hr = (
        round(mean_z2 / gpu_hours_pair, 3) if (mean_z2 is not None and gpu_hours_pair and gpu_hours_pair > 0) else None
    )
    # Analytical Fisher information in pp^-2 per GPU-hour: (2.8016 / MDD_80%)^2 / gpu_hours_pair
    anal_fisher_pp2_per_gpu_hr = (
        round(((Z_80_POWER / med_mdd) ** 2) / gpu_hours_pair, 4)
        if (med_mdd and med_mdd > 0 and gpu_hours_pair and gpu_hours_pair > 0)
        else None
    )
    return {
        "n_pairs": len(rows),
        "median_mdd_80pct_pp": med_mdd,
        "median_paired_se": round(float(np.median([r["paired_se"] for r in rows if r.get("paired_se") is not None])), 6)
        if rows
        else None,
        "median_variance_reduction": round(
            float(np.median([r["variance_reduction"] for r in rows if r.get("variance_reduction") is not None])), 3
        )
        if rows
        else None,
        "sign_agreement_all": f"{sign_matches}/{sign_total}",
        "sign_agreement_ge1pp": f"{sign_matches_gt1pp}/{sign_total_gt1pp}",
        "mean_paired_z2": round(mean_z2, 3) if mean_z2 is not None else None,
        "gpu_hours_pair": round(gpu_hours_pair, 4) if gpu_hours_pair is not None else None,
        "empirical_z2_per_gpu_hr": fisher_per_gpu_hr,
        "analytical_info_pp2_per_gpu_hr": anal_fisher_pp2_per_gpu_hr,
        "pairs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase 4 (#193 / COORD-1820).")
    parser.add_argument(
        "--dec-eval-paired",
        default=None,
        help="Path or s3:// URL to Finelog-enriched december_eval_paired.json (defaults to committed data/phase4_december_eval_paired.json when omitted).",
    )
    parser.add_argument(
        "--rno-v2-scores",
        default="s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v2/scores",
    )
    parser.add_argument(
        "--e08-v2-scores",
        default="s3://marin-us-east-08a/marin/users/benfeuer/agentic-macro-bpb/v2/scores",
    )
    parser.add_argument(
        "--rno-v4-scores",
        default="s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v4/scores",
    )
    parser.add_argument(
        "--e08-v4-scores",
        default="s3://marin-us-east-08a/marin/users/benfeuer/agentic-macro-bpb/v4/scores",
    )
    parser.add_argument(
        "--out-s3",
        default="s3://marin-us-east-08a/marin/users/benfeuer/agentic-macro-bpb/v4/phase4_report.json",
    )
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--emit-b64-gz", action="store_true")
    args = parser.parse_args()

    configure_coreweave_s3()
    dec = json.loads(DEC_JSON.read_text())
    prereg = json.loads(PREREG_JSON.read_text())

    if args.dec_eval_paired:
        if args.dec_eval_paired.startswith(("s3://", "gs://")):
            dec_eval = json.loads(StoragePath(args.dec_eval_paired).read_text())
        else:
            dec_eval = json.loads(Path(args.dec_eval_paired).read_text())
    elif LOCAL_DEC_EVAL_PAIRED.exists():
        dec_eval = json.loads(LOCAL_DEC_EVAL_PAIRED.read_text())
    else:
        dec_eval = json.loads(
            StoragePath("s3://marin-us-east-08a/marin/users/benfeuer/agentic-macro-bpb/v4/december_eval_paired.json").read_text()
        )

    # Single checkpoint-validity filter for paired FineStore archives: `snowball-1005-sft` (`inputs/1005`,
    # authoritative 14.65% in december_scores.json) is NOT the `packed-1005-eot` archive, so exclude it
    # uniformly from archive-derived targets, paired lookups, GPU-hour medians, and final eval summaries.
    excluded_archive_ckpts = frozenset({"snowball-1005-sft"})

    ag6_pct: dict[str, float] = {}
    for c in dec["checkpoints"]:
        if c.get("agent_6_mean") is not None:
            ag6_pct[c["id"]] = float(c["agent_6_mean"])
        elif (c.get("scores") or {}).get("agent_6_mean") is not None:
            ag6_pct[c["id"]] = float(c["scores"]["agent_6_mean"])
    for cid, crec in dec_eval["checkpoints"].items():
        if cid in excluded_archive_ckpts:
            continue
        if crec.get("agent_6_mean_pct") is not None:
            ag6_pct[cid] = float(crec["agent_6_mean_pct"])

    ag6_paired_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for gname, rows in dec_eval["paired_agent6"].items():
        for r in rows:
            if r["a"] in excluded_archive_ckpts or r["b"] in excluded_archive_ckpts:
                continue
            ag6_paired_lookup[(r["a"], r["b"])] = r

    # Load all available v2 score docs across rno2a and us-east-08a
    all_v2_ids = (
        prereg["checkpoint_sequences"]["snowball_existing_v2"]
        + prereg["checkpoint_sequences"]["snowball_close_merges_v2"]
        + prereg["checkpoint_sequences"]["mochi_existing_v2"]
        + [c["id"] for c in prereg["checkpoint_sequences"]["mochi_heldout_multistep_new"]]
    )
    v2_docs: dict[str, dict[str, Any]] = {}
    for cid in all_v2_ids:
        for root in (args.e08_v2_scores, args.rno_v2_scores):
            doc = load_json_if_exists(prefix_join(root, f"{cid}.json"))
            if doc is not None:
                v2_docs[cid] = doc
                break
    logger.info("Loaded %d v2 score docs: %s", len(v2_docs), sorted(v2_docs.keys()))

    # Extract measured GPU-hour costs from v2 score docs AND dec_eval
    v2_timings = {}
    for cid, doc in v2_docs.items():
        t = doc.get("timing") or {}
        if t.get("total_gpus"):
            # Full v2 scored ~1,860 Qs x 16 choices (~29,760 seqs); C10 only needs 827 Qs x 6 choices (~4,962 seqs)
            n_q_full = max(int(doc.get("n_scored") or 1860), 1)
            tot_gpus = float(t["total_gpus"])
            startup_hr = float(t.get("startup_seconds", 0.0)) * tot_gpus / 3600.0
            scoring_hr = float(t.get("scoring_seconds", 0.0)) * tot_gpus / 3600.0
            # Scale scoring time proportionally by choice-evaluations (C10 = 827*6 / (1860*16) = 0.1667x of full v2)
            tot_choices_full = sum(len(q.get("choice_lls") or []) for q in doc["questions"])
            c10_choices = 827 * 6
            frac_c10 = min(1.0, c10_choices / max(tot_choices_full, 1))
            v2_timings[cid] = {
                "family": doc.get("family"),
                "gpu_type": t.get("gpu_type"),
                "total_gpus": int(tot_gpus),
                "startup_gpu_hr": round(startup_hr, 4),
                "full_v2_scoring_gpu_hr": round(scoring_hr, 4),
                "c10_est_scoring_gpu_hr": round(scoring_hr * frac_c10, 4),
                "c10_est_total_gpu_hr": round(startup_hr + scoring_hr * frac_c10, 4),
            }

    # Eval GPU-hours summary (per single checkpoint and per pair, applying the same validity filter)
    eval_gpu_hrs_by_family: dict[str, list[float]] = defaultdict(list)
    for cid, crec in dec_eval["checkpoints"].items():
        if cid in excluded_archive_ckpts:
            continue
        gh = crec.get("total_agent6_gpu_hours")
        if gh is not None:
            fam = "snowball" if cid.startswith("snowball") else "mochi"
            eval_gpu_hrs_by_family[fam].append(float(gh))

    # Per-family GPU-hours (H100-hr for Snowball, GB200-hr for Mochi) for apples-to-apples hardware comparison
    def _family_v2_gpu_hr(fam: str) -> tuple[float | None, float | None]:
        rows = [v for v in v2_timings.values() if v.get("family") == fam]
        if not rows:
            rows = list(v2_timings.values())
        if not rows:
            return None, None
        return (
            float(np.median([v["startup_gpu_hr"] for v in rows])),
            float(np.median([v["c10_est_scoring_gpu_hr"] for v in rows])),
        )

    sb_startup_hr, sb_c10_score_hr = _family_v2_gpu_hr("snowball")
    mc_startup_hr, mc_c10_score_hr = _family_v2_gpu_hr("mochi")
    c10_gpu_hr_per_ckpt_scoring = float(
        np.median([v["c10_est_scoring_gpu_hr"] for v in v2_timings.values()])
    ) if v2_timings else None
    eval_gpu_hr_by_fam_med = {
        fam: round(float(np.median(gs)), 3) for fam, gs in eval_gpu_hrs_by_family.items() if gs
    }
    eval_gpu_hr_per_ckpt = float(
        np.median([g for gs in eval_gpu_hrs_by_family.values() for g in gs])
    ) if any(eval_gpu_hrs_by_family.values()) else None

    # ---- Step 1 + Fix 2a: All 10 pre-registered variants M0..M9 ----
    pair_groups = prereg["primary_adjacent_and_close_pairs"]
    marin_slope_ckpts = [
        c
        for c in (
            prereg["checkpoint_sequences"]["snowball_existing_v2"]
            + prereg["checkpoint_sequences"]["mochi_existing_v2"]
        )
        if c != "snowball-v0.2-repeat" and c in v2_docs and c in ag6_pct
    ]
    snowball_slope_ckpts = [c for c in prereg["checkpoint_sequences"]["snowball_existing_v2"] if c != "snowball-v0.2-repeat" and c in v2_docs and c in ag6_pct]
    mochi_slope_ckpts = [c for c in prereg["checkpoint_sequences"]["mochi_existing_v2"] if c in v2_docs and c in ag6_pct]

    variants_2a_report: dict[str, Any] = {}
    items_by_variant: dict[str, dict[str, dict[str, dict[str, tuple[float, str]]]]] = {}

    for spec in VARIANT_SPECS_2A:
        vid = spec["id"]
        c_items = {cid: extract_v2_item_scores(doc, spec) for cid, doc in v2_docs.items()}
        items_by_variant[vid] = c_items
        macro_scores = {cid: macro_score_from_items(im) for cid, im in c_items.items()}

        slope_all = fit_slope_per_pp(marin_slope_ckpts, macro_scores, ag6_pct)
        slope_sb = fit_slope_per_pp(snowball_slope_ckpts, macro_scores, ag6_pct)
        slope_mc = fit_slope_per_pp(mochi_slope_ckpts, macro_scores, ag6_pct)
        # Estimate GPU-hr per pair for this variant (proportional to N_items * K)
        sample_cid = next(iter(c_items))
        n_q_var = sum(len(v) for v in c_items[sample_cid].values())
        choice_ratio = (n_q_var * spec["k"]) / (827 * 6)
        est_pair_gpu_hr_total = (
            2.0 * (float(np.median([v["startup_gpu_hr"] for v in v2_timings.values()])) + c10_gpu_hr_per_ckpt_scoring * choice_ratio)
            if (v2_timings and c10_gpu_hr_per_ckpt_scoring is not None)
            else None
        )
        est_pair_gpu_hr_scoring = (
            2.0 * c10_gpu_hr_per_ckpt_scoring * choice_ratio if c10_gpu_hr_per_ckpt_scoring is not None else None
        )

        group_summaries = {}
        for gname, pairs in pair_groups.items():
            # Use family-specific slope AND family-specific GPU-hours (H100 for Snowball, GB200 for Mochi)
            is_sb = gname.startswith("snowball")
            use_slope = slope_sb["slope_per_pp"] if is_sb else slope_mc["slope_per_pp"]
            if use_slope is None or abs(use_slope) < 1e-9:
                use_slope = slope_all["slope_per_pp"]
            fam_st = sb_startup_hr if is_sb else mc_startup_hr
            fam_sc = sb_c10_score_hr if is_sb else mc_c10_score_hr
            fam_pair_gh = (
                2.0 * (fam_st + fam_sc * choice_ratio) if (fam_st is not None and fam_sc is not None) else est_pair_gpu_hr_total
            )
            group_summaries[gname] = summarize_pair_group(
                pairs,
                c_items,
                ag6_paired_lookup,
                use_slope,
                gpu_hours_pair=fam_pair_gh,
                n_boot=args.n_boot,
            )

        # Also summarize pooled across ALL RL-vs-RL / adjacent pairs using pooled Marin slope
        pooled_close_pairs = pair_groups["snowball_adjacent"] + pair_groups["mochi_close_rl_vs_rl"]
        pooled_summary = summarize_pair_group(
            pooled_close_pairs,
            c_items,
            ag6_paired_lookup,
            slope_all["slope_per_pp"],
            gpu_hours_pair=est_pair_gpu_hr_total,
            n_boot=args.n_boot,
        )

        variants_2a_report[vid] = {
            "spec": spec,
            "n_items": n_q_var,
            "est_pair_gpu_hr_total": round(est_pair_gpu_hr_total, 4) if est_pair_gpu_hr_total else None,
            "est_pair_gpu_hr_scoring_only": round(est_pair_gpu_hr_scoring, 4) if est_pair_gpu_hr_scoring else None,
            "scores_by_checkpoint": {k: round(v, 5) for k, v in sorted(macro_scores.items())},
            "slope_marin_pooled": slope_all,
            "slope_snowball": slope_sb,
            "slope_mochi": slope_mc,
            "groups": group_summaries,
            "pooled_close_rl_pairs": pooled_summary,
        }

    # Pick best 2a continuous margin variant on mochi_close_rl_vs_rl among POSITIVE-slope variants (lowest median MDD_80%_pp)
    margin_candidates = []
    for v in (
        "M1_margin_hardest_k6_raw",
        "M2_margin_hardest_k6_byte",
        "M3_margin_hardest_k6_zscore",
        "M4_lse_margin_k6_byte",
        "M5_margin_hardest_k16_byte",
    ):
        vr = variants_2a_report[v]
        sl_mc = vr["slope_mochi"]["slope_per_pp"]
        sl_all = vr["slope_marin_pooled"]["slope_per_pp"]
        mdd_mc = vr["groups"]["mochi_close_rl_vs_rl"]["median_mdd_80pct_pp"]
        if sl_mc is not None and sl_mc > 0 and sl_all is not None and sl_all > 0 and mdd_mc is not None:
            margin_candidates.append((mdd_mc, v))
    best_2a_margin_id = min(margin_candidates)[1] if margin_candidates else "M4_lse_margin_k6_byte"
    logger.info("Best positive-slope 2a continuous margin on close RL pairs: %s", best_2a_margin_id)

    # ---- Fix 2b: Strictly held-out IRT discriminative item selection ----
    fix_2b_report: dict[str, Any] = {}
    for base_vid in ("M0_c10_zbits", best_2a_margin_id):
        c_items = items_by_variant[base_vid]
        base_gpu_hr = variants_2a_report[base_vid]["est_pair_gpu_hr_total"]
        proto_res: dict[str, Any] = {}

        # Protocol 1: Cross-family Snowball -> Mochi
        sb_fit = prereg["step2_fixes"]["fix_2b_irt_discriminative_item_selection"]["protocols"][0]["fit_checkpoints"]
        sel_sb = fit_irt_weights(sb_fit, c_items, ag6_pct)
        p1: dict[str, Any] = {}
        for sname, wmap in sel_sb.items():
            # Fit slope on fit checkpoints ONLY (Snowball) AND report Mochi slope too for transparency
            sc_all = {cid: macro_score_from_items(im, wmap) for cid, im in c_items.items()}
            sl_fit = fit_slope_per_pp(sb_fit, sc_all, ag6_pct)
            sl_mc = fit_slope_per_pp(mochi_slope_ckpts, sc_all, ag6_pct)
            n_kept = sum(len(v) for v in wmap.values())
            frac = n_kept / max(variants_2a_report[base_vid]["n_items"], 1)
            sel_gpu_hr = (
                2.0 * (float(np.median([v["startup_gpu_hr"] for v in v2_timings.values()])) + c10_gpu_hr_per_ckpt_scoring * frac)
                if (v2_timings and c10_gpu_hr_per_ckpt_scoring is not None)
                else base_gpu_hr
            )
            p1[sname] = {
                "n_items_kept": n_kept,
                "slope_on_fit_snowball": sl_fit,
                "slope_on_eval_mochi": sl_mc,
                "mochi_sft_to_rl": summarize_pair_group(
                    pair_groups["mochi_sft_to_rl"], c_items, ag6_paired_lookup, sl_mc["slope_per_pp"], weights=wmap, gpu_hours_pair=sel_gpu_hr, n_boot=args.n_boot
                ),
                "mochi_close_rl_vs_rl": summarize_pair_group(
                    pair_groups["mochi_close_rl_vs_rl"], c_items, ag6_paired_lookup, sl_mc["slope_per_pp"], weights=wmap, gpu_hours_pair=sel_gpu_hr, n_boot=args.n_boot
                ),
                "mochi_heldout_multistep_adjacent": summarize_pair_group(
                    pair_groups["mochi_heldout_multistep_adjacent"], c_items, ag6_paired_lookup, sl_mc["slope_per_pp"], weights=wmap, gpu_hours_pair=sel_gpu_hr, n_boot=args.n_boot
                ),
                "null_control_v02_repeat": summarize_pair_group(
                    pair_groups["snowball_null_control"], c_items, ag6_paired_lookup, sl_fit["slope_per_pp"], weights=wmap, gpu_hours_pair=sel_gpu_hr, n_boot=args.n_boot
                ),
            }
        proto_res["2b_cross_family_snowball_to_mochi"] = p1

        # Protocol 2: Within-Mochi (7 existing) -> held-out big-mochi-rl-step105/150/200
        mc_fit = prereg["step2_fixes"]["fix_2b_irt_discriminative_item_selection"]["protocols"][1]["fit_checkpoints"]
        sel_mc = fit_irt_weights(mc_fit, c_items, ag6_pct)
        p2: dict[str, Any] = {}
        for sname, wmap in sel_mc.items():
            sc_all = {cid: macro_score_from_items(im, wmap) for cid, im in c_items.items()}
            sl_fit = fit_slope_per_pp(mc_fit, sc_all, ag6_pct)
            n_kept = sum(len(v) for v in wmap.values())
            frac = n_kept / max(variants_2a_report[base_vid]["n_items"], 1)
            sel_gpu_hr = (
                2.0 * (float(np.median([v["startup_gpu_hr"] for v in v2_timings.values()])) + c10_gpu_hr_per_ckpt_scoring * frac)
                if (v2_timings and c10_gpu_hr_per_ckpt_scoring is not None)
                else base_gpu_hr
            )
            p2[sname] = {
                "n_items_kept": n_kept,
                "slope_on_fit_mochi": sl_fit,
                "mochi_heldout_multistep_adjacent": summarize_pair_group(
                    pair_groups["mochi_heldout_multistep_adjacent"], c_items, ag6_paired_lookup, sl_fit["slope_per_pp"], weights=wmap, gpu_hours_pair=sel_gpu_hr, n_boot=args.n_boot
                ),
                "null_control_v02_repeat": summarize_pair_group(
                    pair_groups["snowball_null_control"], c_items, ag6_paired_lookup, sl_fit["slope_per_pp"], weights=wmap, gpu_hours_pair=sel_gpu_hr, n_boot=args.n_boot
                ),
            }
        proto_res["2b_within_mochi_to_bigmochi"] = p2

        # Protocol 3: Leave-two-out (leave pair out) CV on Mochi close RL-vs-RL pairs
        loao_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for a, b in pair_groups["mochi_close_rl_vs_rl"]:
            fit_set = [c for c in mc_fit if c not in (a, b)]
            sel_lo = fit_irt_weights(fit_set, c_items, ag6_pct)
            for sname, wmap in sel_lo.items():
                sc_fit = {cid: macro_score_from_items(im, wmap) for cid, im in c_items.items()}
                sl_lo = fit_slope_per_pp(fit_set, sc_fit, ag6_pct)
                st = paired_macro_stats(c_items[a], c_items[b], weights=wmap, n_boot=min(args.n_boot, 4000))
                ev = ag6_paired_lookup.get((a, b))
                mdd = (
                    round(Z_80_POWER * st["paired_se"] / abs(sl_lo["slope_per_pp"]), 4)
                    if (sl_lo["slope_per_pp"] and abs(sl_lo["slope_per_pp"]) > 1e-9 and st.get("paired_se"))
                    else None
                )
                loao_rows[sname].append(
                    {
                        "a": a,
                        "b": b,
                        **st,
                        "slope_fit_excl_pair": sl_lo["slope_per_pp"],
                        "mdd_80pct_pp": mdd,
                        "ag6_delta_pp": ev.get("delta_ag6_pp") if ev else None,
                    }
                )
        proto_res["2b_mochi_leave_pair_out_cv"] = {
            sname: {
                "n_pairs": len(rows),
                "median_mdd_80pct_pp": round(float(np.median([r["mdd_80pct_pp"] for r in rows if r["mdd_80pct_pp"] is not None])), 4)
                if any(r["mdd_80pct_pp"] is not None for r in rows)
                else None,
                "sign_agreement_all": f"{sum(1 for r in rows if r['ag6_delta_pp'] and r['delta'] and (r['ag6_delta_pp']*r['delta']>0))}/{sum(1 for r in rows if r['ag6_delta_pp'] and r['delta'])}",
                "mean_paired_z2": round(float(np.mean([r["paired_z"] ** 2 for r in rows if r.get("paired_z") is not None])), 3)
                if rows
                else None,
                "pairs": rows,
            }
            for sname, rows in loao_rows.items()
        }

        fix_2b_report[base_vid] = proto_res

    # ---- Fix 2c: Analytical Power Analysis ----
    power_targets = prereg["step2_fixes"]["fix_2c_bigger_bank_and_power"]["power_targets_pp"]
    power_analysis: dict[str, Any] = {}
    for vid in ("M0_c10_zbits", best_2a_margin_id, "M8_margin_allsteps_1500", "M9_zbits_allsteps_1500"):
        vr = variants_2a_report[vid]
        n0 = vr["n_items"]
        mdd0_all = vr["pooled_close_rl_pairs"]["median_mdd_80pct_pp"]
        mdd0_mc = vr["groups"]["mochi_close_rl_vs_rl"]["median_mdd_80pct_pp"]
        mdd0_sb = vr["groups"]["snowball_adjacent"]["median_mdd_80pct_pp"]
        startup_pair_hr = (
            2.0 * float(np.median([v["startup_gpu_hr"] for v in v2_timings.values()])) if v2_timings else None
        )
        scoring_hr_per_q_pair = (
            (vr["est_pair_gpu_hr_scoring_only"] / n0) if (vr["est_pair_gpu_hr_scoring_only"] and n0 > 0) else None
        )
        curves = {}
        for label, mdd0 in (("pooled_close_rl", mdd0_all), ("mochi_close_rl", mdd0_mc), ("snowball_adjacent", mdd0_sb)):
            if mdd0 is None:
                continue
            pts = {}
            for d_pp in power_targets:
                n_req = int(math.ceil(n0 * (mdd0 / d_pp) ** 2))
                gh_scoring = round(scoring_hr_per_q_pair * n_req, 4) if scoring_hr_per_q_pair else None
                gh_total = round(startup_pair_hr + gh_scoring, 4) if (startup_pair_hr is not None and gh_scoring is not None) else None
                pts[f"{d_pp}pp"] = {
                    "n_questions_80pct": n_req,
                    "est_pair_gpu_hr_scoring_only": gh_scoring,
                    "est_pair_gpu_hr_with_startup": gh_total,
                }
            curves[label] = {"n_current": n0, "current_mdd_80pct_pp": mdd0, "targets": pts}
        power_analysis[vid] = curves

    # ---- Fix 2c (Empirical v4_bigbank) & Fix 2d (Empirical v4_onpolicy) when present on S3 ----
    extra_banks_report: dict[str, Any] = {}
    for bname, sub_dir in (("v4_bigbank", "bigbank"), ("v4_onpolicy_choice", "onpolicy_choice"), ("v4_onpolicy_group", "onpolicy_group")):
        b_docs: dict[str, dict[str, Any]] = {}
        for cid in all_v2_ids:
            for root in (args.e08_v4_scores, args.rno_v4_scores):
                doc = load_json_if_exists(prefix_join(root, f"{sub_dir}/{cid}.json"))
                if doc is not None:
                    b_docs[cid] = doc
                    break
        if len(b_docs) < 2:
            extra_banks_report[bname] = {"status": "not_yet_scored", "n_checkpoints": len(b_docs)}
            continue

        # Measure real per-family GPU-hours from this bank's score docs (H100 for Snowball, GB200 for Mochi)
        gh_tot_fam: dict[str, list[float]] = defaultdict(list)
        gh_sc_fam: dict[str, list[float]] = defaultdict(list)
        for cid, d in b_docs.items():
            fam = "snowball" if cid.startswith("snowball") else "mochi"
            t = d.get("timing") or {}
            if t.get("standalone_gpu_hours"):
                gh_tot_fam[fam].append(float(t["standalone_gpu_hours"]))
            if t.get("scoring_gpu_hours"):
                gh_sc_fam[fam].append(float(t["scoring_gpu_hours"]))
        pair_gh_tot_by_fam = {f: round(2.0 * float(np.median(v)), 4) for f, v in gh_tot_fam.items() if v}
        pair_gh_sc_by_fam = {f: round(2.0 * float(np.median(v)), 4) for f, v in gh_sc_fam.items() if v}

        bank_metrics: dict[str, Any] = {}
        kinds = ("neg_zbits", "lse_margin_byte", "margin_byte", "margin_raw", "margin_z", "acc_norm")
        for kind in kinds:
            c_items = {cid: extract_bank_item_scores(doc, kind) for cid, doc in b_docs.items()}
            macro_scores = {cid: macro_score_from_items(im) for cid, im in c_items.items()}
            avail_all = [c for c in b_docs if c != "snowball-v0.2-repeat" and c in ag6_pct]
            avail_mc = [c for c in avail_all if not c.startswith("snowball")]
            avail_mc_existing = [c for c in avail_mc if not c.startswith("big-mochi-rl")]
            avail_sb = [c for c in avail_all if c.startswith("snowball")]
            sl_all = {**fit_slope_per_pp(avail_all, macro_scores, ag6_pct), "fit_ids": sorted(avail_all)}
            sl_mc = {**fit_slope_per_pp(avail_mc, macro_scores, ag6_pct), "fit_ids": sorted(avail_mc)}
            sl_mc_existing = {
                **fit_slope_per_pp(avail_mc_existing, macro_scores, ag6_pct),
                "fit_ids": sorted(avail_mc_existing),
            }
            sl_sb = {**fit_slope_per_pp(avail_sb, macro_scores, ag6_pct), "fit_ids": sorted(avail_sb)}

            grp_out = {}
            for gname, pairs in pair_groups.items():
                fam = "snowball" if gname.startswith("snowball") else "mochi"
                if fam == "snowball":
                    use_sl = sl_sb["slope_per_pp"]
                elif gname == "mochi_heldout_multistep_adjacent" and sl_mc_existing["slope_per_pp"] is not None:
                    # Calibrate held-out big-mochi-rl strictly on existing Mochi checkpoints (excluding big-mochi-rl)
                    use_sl = sl_mc_existing["slope_per_pp"]
                else:
                    use_sl = sl_mc["slope_per_pp"]
                if use_sl is None or abs(use_sl) < 1e-9:
                    use_sl = sl_all["slope_per_pp"]
                use_gh = pair_gh_tot_by_fam.get(fam)
                res = summarize_pair_group(
                    pairs, c_items, ag6_paired_lookup, use_sl, gpu_hours_pair=use_gh, n_boot=args.n_boot
                )
                if res["n_pairs"] > 0:
                    grp_out[gname] = res
            sample_cid = next(iter(c_items))
            bank_metrics[kind] = {
                "n_items": sum(len(v) for v in c_items[sample_cid].values()),
                "scores_by_checkpoint": {k: round(v, 5) for k, v in sorted(macro_scores.items())},
                "slope_all": sl_all,
                "slope_mochi": sl_mc,
                "slope_mochi_existing4": sl_mc_existing,
                "slope_snowball": sl_sb,
                "groups": grp_out,
            }
        extra_banks_report[bname] = {
            "status": "scored",
            "n_checkpoints": len(b_docs),
            "checkpoints": sorted(b_docs.keys()),
            "measured_pair_gpu_hr_total_by_family": pair_gh_tot_by_fam,
            "measured_pair_gpu_hr_scoring_by_family": pair_gh_sc_by_fam,
            "metrics": bank_metrics,
        }

    # ---- Eval Policy Paired Resolution Summary ----
    eval_summary: dict[str, Any] = {
        "median_gpu_hr_per_ckpt": round(eval_gpu_hr_per_ckpt, 3) if eval_gpu_hr_per_ckpt else None,
        "median_gpu_hr_per_pair": round(2.0 * eval_gpu_hr_per_ckpt, 3) if eval_gpu_hr_per_ckpt else None,
        "median_gpu_hr_per_ckpt_by_family": eval_gpu_hr_by_fam_med,
        "median_gpu_hr_per_pair_by_family": {k: round(2.0 * v, 3) for k, v in eval_gpu_hr_by_fam_med.items()},
        "gpu_hr_by_family": {k: [round(x, 2) for x in v] for k, v in eval_gpu_hrs_by_family.items()},
        "groups": {},
    }
    for gname, rows in dec_eval["paired_agent6"].items():
        valid = [
            r
            for r in rows
            if r.get("complete_6") and r["a"] not in excluded_archive_ckpts and r["b"] not in excluded_archive_ckpts
        ]
        if not valid:
            continue
        med_se = float(np.median([r["paired_se_pp"] for r in valid]))
        med_mdd = float(np.median([r["mdd_80pct_pp"] for r in valid]))
        med_vr = float(np.median([r["variance_reduction"] for r in valid if r.get("variance_reduction")]))
        mean_z2 = float(np.mean([r["paired_z"] ** 2 for r in valid if r.get("paired_z") is not None]))
        fam = "snowball" if gname.startswith("snowball") else "mochi"
        fam_gh = eval_gpu_hr_by_fam_med.get(fam, eval_gpu_hr_per_ckpt)
        pair_gh = 2.0 * fam_gh if fam_gh else None
        eval_summary["groups"][gname] = {
            "n_pairs": len(valid),
            "family_gpu_type": "H100" if fam == "snowball" else "GB200",
            "pair_gpu_hours": round(pair_gh, 3) if pair_gh else None,
            "median_paired_se_pp": round(med_se, 4),
            "median_mdd_80pct_pp": round(med_mdd, 4),
            "median_variance_reduction": round(med_vr, 3),
            "mean_paired_z2": round(mean_z2, 3),
            "empirical_z2_per_gpu_hr": round(mean_z2 / pair_gh, 5) if pair_gh else None,
            "analytical_info_pp2_per_gpu_hr": round(((1.0 / med_se) ** 2) / pair_gh, 5) if pair_gh else None,
        }

    report = {
        "version": "v4_phase4_report",
        "issue": "https://github.com/marin-community/marin-logbooks/issues/193",
        "v2_checkpoints_loaded": sorted(v2_docs.keys()),
        "ag6_pct": {k: round(v, 4) for k, v in sorted(ag6_pct.items())},
        "v2_timings": v2_timings,
        "december_eval_paired_summary": eval_summary,
        "step1_and_fix_2a": variants_2a_report,
        "best_2a_margin_id": best_2a_margin_id,
        "fix_2b_irt": fix_2b_report,
        "fix_2c_power_analysis": power_analysis,
        "empirical_phase4_banks": extra_banks_report,
    }

    StoragePath(args.out_s3).write_text(json.dumps(report, indent=2))
    logger.info("Wrote %s", args.out_s3)

    if args.emit_b64_gz:
        blob = base64.b64encode(gzip.compress(json.dumps(report).encode("utf-8"))).decode("ascii")
        print("<<<PHASE4_REPORT_GZ_B64_START>>>")
        for i in range(0, len(blob), 1200):
            print(blob[i : i + 1200])
        print("<<<PHASE4_REPORT_GZ_B64_END>>>")


if __name__ == "__main__":
    main()
