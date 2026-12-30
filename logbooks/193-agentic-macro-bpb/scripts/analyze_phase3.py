# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Phase 3 statistical analysis (#193):
  Part 1: Paloma macro BPB (16 subsets), Uncheatable-eval BPB (7 subsets), C10 (Phase 2),
          and template-free C10_plain across all post-trained cohorts — direct Spearman rho,
          forward partials partial(C10 | Paloma / Uncheatable / both), and reverse partials
          partial(Paloma / Uncheatable | C10 / other), with 10,000-resample model bootstrap CIs.
  Part 2: Base-model pre->post test across the 13 pre-registered base->post lineages (base
          C10_plain, base Paloma, base Uncheatable predicting post-trained agentic scores, plus
          forward & reverse partials) and within-pair base->post deltas.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_phase2_variants import bootstrap_corr_ci

REPO_ROOT = Path(__file__).resolve().parents[3]
PREREG_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase3_preregistration.json"
STEP2_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase2_step2_report.json"
DEC_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/december_scores.json"

DEFAULT_SCORE_ROOTS = (
    "s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v3/scores",
    "s3://marin-us-east-08a/marin/users/benfeuer/agentic-macro-bpb/v3/scores",
    "s3://marin-us-east-02a/marin/users/benfeuer/agentic-macro-bpb/v3/scores",
)
DEFAULT_OUT_S3 = "s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v3/phase3_report.json"


def _ols_residualize(y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Residualize 1D vector y on columns of 2D matrix Z (plus intercept)."""
    X = np.column_stack([np.ones(len(y), dtype=np.float64), Z])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def partial_rank_corr(x: np.ndarray, y: np.ndarray, Z: np.ndarray, sign_x: int = 1) -> float:
    """Partial Spearman correlation between sign_x * x and y controlling for columns of Z (1 or more covariates)."""
    if len(x) < Z.shape[1] + 3:
        return float("nan")
    rx = rankdata(sign_x * x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    rZ = np.column_stack([rankdata(Z[:, j]).astype(np.float64) for j in range(Z.shape[1])])
    ex = _ols_residualize(rx, rZ)
    ey = _ols_residualize(ry, rZ)
    den = float(np.linalg.norm(ex) * np.linalg.norm(ey))
    if den <= 1e-12:
        return float("nan")
    return float(np.clip(np.dot(ex, ey) / den, -1.0, 1.0))


def _batch_corr_vec(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation between 2D arrays A and B of shape (B_boot, N)."""
    a = A - A.mean(axis=1, keepdims=True)
    b = B - B.mean(axis=1, keepdims=True)
    den = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 1e-12, np.sum(a * b, axis=1) / den, np.nan)


def bootstrap_partial_rank_corr(
    x: np.ndarray,
    y: np.ndarray,
    Z: np.ndarray,
    sign_x: int = 1,
    *,
    n_boot: int = 10_000,
    seed: int = 20261229,
) -> dict[str, Any]:
    pt = partial_rank_corr(x, y, Z, sign_x=sign_x)
    n = len(x)
    k = Z.shape[1]
    if n < k + 3 or math.isnan(pt):
        return {"n": n, "r_partial": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    rx = rankdata(sign_x * x[idx], axis=1).astype(np.float64)
    ry = rankdata(y[idx], axis=1).astype(np.float64)
    if k == 1:
        rz = rankdata(Z[:, 0][idx], axis=1).astype(np.float64)
        rxy = _batch_corr_vec(rx, ry)
        rxz = _batch_corr_vec(rx, rz)
        ryz = _batch_corr_vec(ry, rz)
        den = np.sqrt(np.maximum(0.0, (1.0 - rxz * rxz) * (1.0 - ryz * ryz)))
        with np.errstate(divide="ignore", invalid="ignore"):
            vals = np.where(den > 1e-9, np.clip((rxy - rxz * ryz) / den, -1.0, 1.0), np.nan)
    elif k == 2:
        rz1 = rankdata(Z[:, 0][idx], axis=1).astype(np.float64)
        rz2 = rankdata(Z[:, 1][idx], axis=1).astype(np.float64)
        # Residualize rx, ry on rz1 first (1-covariate), then on rz2_resid
        rxy = _batch_corr_vec(rx, ry)
        rx1 = _batch_corr_vec(rx, rz1)
        ry1 = _batch_corr_vec(ry, rz1)
        rx2 = _batch_corr_vec(rx, rz2)
        ry2 = _batch_corr_vec(ry, rz2)
        r12 = _batch_corr_vec(rz1, rz2)
        with np.errstate(divide="ignore", invalid="ignore"):
            d12 = np.sqrt(np.maximum(0.0, 1.0 - r12 * r12))
            rxy_1 = (rxy - rx1 * ry1) / np.sqrt(np.maximum(0.0, (1.0 - rx1 * rx1) * (1.0 - ry1 * ry1)))
            rx2_1 = (rx2 - rx1 * r12) / (np.sqrt(np.maximum(0.0, 1.0 - rx1 * rx1)) * d12)
            ry2_1 = (ry2 - ry1 * r12) / (np.sqrt(np.maximum(0.0, 1.0 - ry1 * ry1)) * d12)
            den = np.sqrt(np.maximum(0.0, (1.0 - rx2_1 * rx2_1) * (1.0 - ry2_1 * ry2_1)))
            vals = np.where(den > 1e-9, np.clip((rxy_1 - rx2_1 * ry2_1) / den, -1.0, 1.0), np.nan)
    else:
        vals = np.array([partial_rank_corr(x[i], y[i], Z[i], sign_x=sign_x) for i in idx], dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    if not len(vals):
        return {"n": n, "r_partial": round(pt, 4), "ci95": [None, None]}
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"n": n, "r_partial": round(pt, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def corr_summary(x: np.ndarray, y: np.ndarray, sign: int, *, n_boot: int = 10_000, seed: int = 20261229) -> dict[str, Any]:
    pt, lo, hi = bootstrap_corr_ci(x, y, sign, n_boot=n_boot, seed=seed)
    return {
        "n": int(len(x)),
        "spearman": round(pt, 4) if not math.isnan(pt) else None,
        "ci95": [
            round(lo, 4) if not math.isnan(lo) else None,
            round(hi, 4) if not math.isnan(hi) else None,
        ],
    }


def load_p3_scores(score_roots: list[str], model_ids: list[str]) -> dict[str, dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}
    for mid in model_ids:
        for root in score_roots:
            sp = StoragePath(prefix_join(root, f"{mid}.json"))
            try:
                if sp.exists():
                    docs[mid] = json.loads(sp.read_text())
                    break
            except Exception:
                continue
    return docs


def extract_p3_row(doc: dict[str, Any]) -> dict[str, Any]:
    pal = doc.get("paloma") or {}
    unc = doc.get("uncheatable") or {}
    c10p = doc.get("c10_plain_summary") or {}
    return {
        "model_id": doc["model_id"],
        "is_base": bool(doc.get("is_base", False)),
        "family": doc.get("family"),
        "weights": doc.get("weights"),
        "revision": doc.get("revision"),
        "paloma_macro_bpb": pal.get("macro_bpb"),
        "uncheatable_macro_bpb": unc.get("macro_bpb"),
        "c10_plain_dev": (c10p.get("dev") or {}).get("c10_plain_zbits"),
        "c10_plain_held_out": (c10p.get("held_out") or {}).get("c10_plain_zbits"),
        "c10_plain_full": (c10p.get("full") or {}).get("c10_plain_zbits"),
        "c10_plain_acc_full": (c10p.get("full") or {}).get("c10_plain_acc_norm"),
        "c10_plain_item_sd": (c10p.get("full") or {}).get("item_sd_zbits"),
        "paloma_subsets": {k: v["bpb"] for k, v in (pal.get("subsets") or {}).items()},
        "uncheatable_subsets": {k: v["bpb"] for k, v in (unc.get("subsets") or {}).items()},
        "tokenizer_probe": doc.get("tokenizer_probe"),
        "timing": doc.get("timing"),
    }


def run_panel_analysis(
    records: list[dict[str, Any]],
    target_key: str,
    *,
    metric_specs: list[tuple[str, int]],
    partial_specs: list[tuple[str, str, int, list[str]]],
    n_boot: int,
) -> dict[str, Any]:
    out_direct: dict[str, Any] = {}
    for mkey, sign in metric_specs:
        sub = [r for r in records if r.get(target_key) is not None and r.get(mkey) is not None]
        if len(sub) < 4:
            out_direct[mkey] = {"n": len(sub), "spearman": None, "ci95": [None, None]}
            continue
        x = np.array([float(r[mkey]) for r in sub], dtype=np.float64)
        y = np.array([float(r[target_key]) for r in sub], dtype=np.float64)
        out_direct[mkey] = corr_summary(x, y, sign, n_boot=n_boot)

    out_partials: dict[str, Any] = {}
    for label, x_key, sign_x, z_keys in partial_specs:
        sub = [
            r
            for r in records
            if r.get(target_key) is not None
            and r.get(x_key) is not None
            and all(r.get(zk) is not None for zk in z_keys)
        ]
        if len(sub) < len(z_keys) + 3:
            out_partials[label] = {"n": len(sub), "r_partial": None, "ci95": [None, None]}
            continue
        x = np.array([float(r[x_key]) for r in sub], dtype=np.float64)
        y = np.array([float(r[target_key]) for r in sub], dtype=np.float64)
        Z = np.column_stack([np.array([float(r[zk]) for r in sub], dtype=np.float64) for zk in z_keys])
        out_partials[label] = bootstrap_partial_rank_corr(x, y, Z, sign_x=sign_x, n_boot=n_boot)

    return {
        "target": target_key,
        "n_available": sum(
            1
            for r in records
            if r.get(target_key) is not None and any(r.get(mk) is not None for mk, _ in metric_specs)
        ),
        "direct": out_direct,
        "partials": out_partials,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase 3 Paloma/uncheatable controls and base->post test (#193).")
    parser.add_argument("--score-roots", nargs="+", default=list(DEFAULT_SCORE_ROOTS))
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    parser.add_argument("--out-local", default=None)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--emit-b64-gz", action="store_true", help="Emit gzip+base64 JSON markers on stdout for local archival without Mac S3 reads.")
    args = parser.parse_args()

    configure_coreweave_s3()
    prereg = json.loads(PREREG_JSON.read_text())
    s2 = json.loads(STEP2_JSON.read_text())
    dec = json.loads(DEC_JSON.read_text())

    s2_by_id = {m["id"]: m for m in s2["models"]}
    dec_by_id = {c["id"]: c for c in dec["checkpoints"]}

    all_candidate_ids = list(s2_by_id.keys()) + [p["base_id"] for p in prereg["base_to_post_pairs"]]
    p3_docs = load_p3_scores(args.score_roots, all_candidate_ids)
    p3_rows = {mid: extract_p3_row(doc) for mid, doc in p3_docs.items()}

    # Build enriched post-trained records combining Phase 2 C10, December/October scores, and Phase 3 scores.
    post_records: dict[str, dict[str, Any]] = {}
    for mid, m in s2_by_id.items():
        ds = m.get("december_scores") or {}
        os_ = m.get("october_scores") or {}
        p3r = p3_rows.get(mid, {})
        c_dec = dec_by_id.get(mid, {})
        rec = {
            "id": mid,
            "cohorts": m.get("cohorts", []),
            "family": m.get("family"),
            "stage": c_dec.get("stage"),
            "is_marin": any(c.startswith("marin") for c in m.get("cohorts", [])),
            "C10": (m.get("metrics") or {}).get("C10_midlate_k6_hard_zbits"),
            "C10_ho": (m.get("metrics") or {}).get("C10_midlate_k6_hard_zbits__held_out"),
            "C10_plain_dev": p3r.get("c10_plain_dev"),
            "C10_plain_ho": p3r.get("c10_plain_held_out"),
            "C10_plain": p3r.get("c10_plain_full"),
            "paloma_macro_bpb": p3r.get("paloma_macro_bpb"),
            "uncheatable_macro_bpb": p3r.get("uncheatable_macro_bpb"),
            "agent_6_mean": ds.get("agent_6_mean"),
            "all_23_mean": ds.get("all_23_mean"),
            "supergpqa-2500": ds.get("supergpqa-2500"),
            "gpqa-diamond": ds.get("gpqa-diamond") if ds.get("gpqa-diamond") is not None else os_.get("gpqa-diamond"),
            "oct_agent_8_mean": os_.get("oct_agent_8_mean"),
            "ot_tblite_overlap": ds.get("ot-tblite") if ds.get("ot-tblite") is not None else os_.get("ot-tblite-recovery"),
            "tb2_overlap": ds.get("tb2") if ds.get("tb2") is not None else os_.get("tb2-recovery"),
        }
        post_records[mid] = rec

    metric_specs_p1 = [
        ("C10", -1),
        ("C10_plain", -1),
        ("C10_plain_ho", -1),
        ("C10_plain_dev", -1),
        ("paloma_macro_bpb", -1),
        ("uncheatable_macro_bpb", -1),
        ("supergpqa-2500", +1),
        ("gpqa-diamond", +1),
    ]
    partial_specs_p1 = [
        ("partial(C10 | paloma)", "C10", -1, ["paloma_macro_bpb"]),
        ("partial(C10 | uncheatable)", "C10", -1, ["uncheatable_macro_bpb"]),
        ("partial(C10 | paloma + uncheatable)", "C10", -1, ["paloma_macro_bpb", "uncheatable_macro_bpb"]),
        ("partial(C10_plain | paloma)", "C10_plain", -1, ["paloma_macro_bpb"]),
        ("partial(C10_plain | uncheatable)", "C10_plain", -1, ["uncheatable_macro_bpb"]),
        ("partial(C10_plain | paloma + uncheatable)", "C10_plain", -1, ["paloma_macro_bpb", "uncheatable_macro_bpb"]),
        ("partial(paloma | C10)", "paloma_macro_bpb", -1, ["C10"]),
        ("partial(uncheatable | C10)", "uncheatable_macro_bpb", -1, ["C10"]),
        ("partial(paloma | C10 + uncheatable)", "paloma_macro_bpb", -1, ["C10", "uncheatable_macro_bpb"]),
        ("partial(uncheatable | C10 + paloma)", "uncheatable_macro_bpb", -1, ["C10", "paloma_macro_bpb"]),
        ("partial(paloma | C10_plain)", "paloma_macro_bpb", -1, ["C10_plain"]),
        ("partial(uncheatable | C10_plain)", "uncheatable_macro_bpb", -1, ["C10_plain"]),
    ]

    dec_ext_ids = set(s2["panels"]["december_external_only"]["models"])
    oct_ext_ids = set(s2["panels"]["october_external_only"]["models"])
    marin_full23_ids = {c["id"] for c in dec["checkpoints"] if c.get("complete_23")}

    panel_groups = {
        "marin_full23": ([post_records[i] for i in sorted(marin_full23_ids)], ["agent_6_mean", "all_23_mean"]),
        "snowball_full23": (
            [post_records[i] for i in sorted(marin_full23_ids) if post_records[i]["family"] == "snowball"],
            ["agent_6_mean", "all_23_mean"],
        ),
        "mochi_full23": (
            [post_records[i] for i in sorted(marin_full23_ids) if post_records[i]["family"] == "mochi"],
            ["agent_6_mean", "all_23_mean"],
        ),
        "mochi_rl": (
            [post_records[i] for i in sorted(marin_full23_ids) if post_records[i]["family"] == "mochi" and post_records[i]["stage"] == "rl"],
            ["agent_6_mean", "all_23_mean"],
        ),
        "december_external": ([post_records[i] for i in sorted(dec_ext_ids)], ["agent_6_mean", "all_23_mean"]),
        "december_all_with_marin": (
            [post_records[i] for i in sorted(dec_ext_ids | marin_full23_ids)],
            ["agent_6_mean", "all_23_mean"],
        ),
        "october_external": ([post_records[i] for i in sorted(oct_ext_ids)], ["oct_agent_8_mean"]),
        "october_external_excl_qwen3_next": (
            [post_records[i] for i in sorted(oct_ext_ids) if i != "oct-qwen3-next-80b"],
            ["oct_agent_8_mean"],
        ),
        "pooled_external_excl_qnext": (
            [post_records[i] for i in sorted((dec_ext_ids | oct_ext_ids) - {"oct-qwen3-next-80b"})],
            ["ot_tblite_overlap", "tb2_overlap"],
        ),
        "pooled_all": (
            [post_records[i] for i in sorted(dec_ext_ids | oct_ext_ids | marin_full23_ids)],
            ["ot_tblite_overlap", "tb2_overlap"],
        ),
    }

    part1_results: dict[str, Any] = {}
    for pname, (recs, targets) in panel_groups.items():
        part1_results[pname] = {
            tgt: run_panel_analysis(recs, tgt, metric_specs=metric_specs_p1, partial_specs=partial_specs_p1, n_boot=args.n_boot)
            for tgt in targets
        }

    # Check C10_plain vs Phase 2 C10 agreement & Marin-vs-external offset!
    c10_vs_plain: dict[str, Any] = {}
    for cname, recs in [
        ("marin_full23", panel_groups["marin_full23"][0]),
        ("december_external", panel_groups["december_external"][0]),
        ("december_all_with_marin", panel_groups["december_all_with_marin"][0]),
        ("october_external", panel_groups["october_external"][0]),
    ]:
        sub = [r for r in recs if r.get("C10") is not None and r.get("C10_plain") is not None]
        if len(sub) >= 4:
            x = np.array([r["C10"] for r in sub], dtype=np.float64)
            y = np.array([r["C10_plain"] for r in sub], dtype=np.float64)
            c10_vs_plain[cname] = {
                "n": len(sub),
                "spearman_c10_vs_c10plain": round(float(spearmanr(x, y)[0]), 4),
                "mean_c10": round(float(np.mean(x)), 5),
                "mean_c10_plain": round(float(np.mean(y)), 5),
                "mean_diff_plain_minus_c10": round(float(np.mean(y - x)), 5),
            }

    # Part 2: 13 Base -> Post pairs (Pre->Post prediction & Base->Post deltas)
    pair_rows: list[dict[str, Any]] = []
    for pair in prereg["base_to_post_pairs"]:
        bid = pair["base_id"]
        pid = pair["post_id_primary"]
        b = p3_rows.get(bid, {})
        p = post_records.get(pid, {})
        # For October panel, Snowball maps base -> snowball-v0.1 (the checkpoint evaluated on October policy)
        oct_pid = "snowball-v0.1" if pair["pair_id"] == "marin-snowball" else pid
        p_oct = post_records.get(oct_pid, {})
        row = {
            "pair_id": pair["pair_id"],
            "family": pair["family"],
            "policy_cohorts": pair["policy_cohorts"],
            "base_id": bid,
            "post_id_primary": pid,
            "post_id_october": oct_pid if "october" in pair["policy_cohorts"] else None,
            "base_scored": bid in p3_rows,
            "post_p3_scored": pid in p3_rows,
            "base_C10_plain": b.get("c10_plain_full"),
            "base_C10_plain_dev": b.get("c10_plain_dev"),
            "base_C10_plain_ho": b.get("c10_plain_held_out"),
            "base_paloma_macro_bpb": b.get("paloma_macro_bpb"),
            "base_uncheatable_macro_bpb": b.get("uncheatable_macro_bpb"),
            "post_C10": p.get("C10"),
            "post_C10_plain": p.get("C10_plain"),
            "post_oct_C10": p_oct.get("C10") if "october" in pair["policy_cohorts"] else None,
            "post_oct_C10_plain": p_oct.get("C10_plain") if "october" in pair["policy_cohorts"] else None,
            "post_paloma_macro_bpb": p.get("paloma_macro_bpb"),
            "post_uncheatable_macro_bpb": p.get("uncheatable_macro_bpb"),
            "post_agent_6_mean": p.get("agent_6_mean"),
            "post_all_23_mean": p.get("all_23_mean"),
            "post_oct_agent_8_mean": p_oct.get("oct_agent_8_mean"),
            "post_ot_tblite_overlap": p.get("ot_tblite_overlap"),
            "post_tb2_overlap": p.get("tb2_overlap"),
        }
        # Within-pair post - base deltas (negative = lower loss / better!)
        for k_b, k_p, k_d in (
            ("base_C10_plain", "post_C10_plain", "delta_C10_plain"),
            ("base_paloma_macro_bpb", "post_paloma_macro_bpb", "delta_paloma_bpb"),
            ("base_uncheatable_macro_bpb", "post_uncheatable_macro_bpb", "delta_uncheatable_bpb"),
        ):
            if row[k_b] is not None and row[k_p] is not None:
                row[k_d] = round(float(row[k_p]) - float(row[k_b]), 5)
            else:
                row[k_d] = None
        pair_rows.append(row)

    metric_specs_p2 = [
        ("base_C10_plain", -1),
        ("base_C10_plain_ho", -1),
        ("base_paloma_macro_bpb", -1),
        ("base_uncheatable_macro_bpb", -1),
        ("post_C10_plain", -1),
        ("post_C10", -1),
    ]
    partial_specs_p2 = [
        ("partial(base_C10_plain | base_paloma)", "base_C10_plain", -1, ["base_paloma_macro_bpb"]),
        ("partial(base_C10_plain | base_uncheatable)", "base_C10_plain", -1, ["base_uncheatable_macro_bpb"]),
        ("partial(base_C10_plain | base_paloma + base_uncheatable)", "base_C10_plain", -1, ["base_paloma_macro_bpb", "base_uncheatable_macro_bpb"]),
        ("partial(base_paloma | base_C10_plain)", "base_paloma_macro_bpb", -1, ["base_C10_plain"]),
        ("partial(base_uncheatable | base_C10_plain)", "base_uncheatable_macro_bpb", -1, ["base_C10_plain"]),
    ]

    oct_pair_rows = [
        {**r, "post_C10": r["post_oct_C10"], "post_C10_plain": r["post_oct_C10_plain"]}
        for r in pair_rows
        if "october" in r["policy_cohorts"]
    ]
    p2_panels = {
        "pre2post_december": (
            [r for r in pair_rows if "december" in r["policy_cohorts"]],
            ["post_agent_6_mean", "post_all_23_mean"],
        ),
        "pre2post_october": (
            oct_pair_rows,
            ["post_oct_agent_8_mean"],
        ),
        "pre2post_all": (
            pair_rows,
            ["post_ot_tblite_overlap", "post_tb2_overlap"],
        ),
    }

    part2_results: dict[str, Any] = {}
    for pname, (recs, targets) in p2_panels.items():
        part2_results[pname] = {
            tgt: run_panel_analysis(recs, tgt, metric_specs=metric_specs_p2, partial_specs=partial_specs_p2, n_boot=args.n_boot)
            for tgt in targets
        }

    report = {
        "version": "phase3-v1",
        "n_p3_scored_total": len(p3_rows),
        "scored_model_ids": sorted(p3_rows.keys()),
        "part1_post_trained_controls": part1_results,
        "c10_vs_c10_plain_comparison": c10_vs_plain,
        "part2_pre_to_post_test": part2_results,
        "base_to_post_pairs": pair_rows,
        "models": {mid: p3_rows[mid] for mid in sorted(p3_rows.keys())},
    }

    payload = json.dumps(report, indent=2) + "\n"
    StoragePath(args.out_s3).write_text(payload)
    if args.out_local:
        Path(args.out_local).write_text(payload)
    print(f"Wrote Phase 3 report ({len(p3_rows)} scored models) -> {args.out_s3}", flush=True)
    if args.emit_b64_gz:
        import base64
        import gzip

        b64 = base64.b64encode(gzip.compress(payload.encode("utf-8"))).decode("ascii")
        print("<<<PHASE3_JSON_GZ_B64_START>>>", flush=True)
        for i in range(0, len(b64), 4000):
            print(b64[i : i + 4000], flush=True)
        print("<<<PHASE3_JSON_GZ_B64_END>>>", flush=True)


if __name__ == "__main__":
    main()
