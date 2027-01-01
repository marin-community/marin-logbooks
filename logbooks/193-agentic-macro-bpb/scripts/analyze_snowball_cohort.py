# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Analyze the COORD-0755 stratified post-trained Snowball cohort (#193).

Runs as an in-region CPU Iris job on cw-us-east-02a (zero Mac S3 reads).
Joins:
  - Verified cohort manifest (55 HF-backed post-trained Snowballs + 6 harvested-only 404s)
  - Clean EvalDash harvested catalog (GPQA-D full-length + canonical agentic benchmarks)
  - December full-23 records (for sb-v0.1, sb-arm-a, sb-v0.2, sb-dk-0921, sb-dk-1005)
  - Per-model Snowball cohort score JSONs (C10_plain, C10_native, GPQA-D unhinted, A3 k=0/50)

Computes:
  - Spearman rho and Kendall tau-b with 10,000-resample bootstrap 95% CIs on:
      * Full stratified cohort
      * Each stratum individually (no_agentic L0, mixed_chat_nonagentic_rlvr L1,
        agentic_sft L2, agentic_rl_merge L3) plus pooled L0+L1 and L2+L3
      * Partial Spearman correlation controlling for ordinal exposure level (L0..L3),
        one-hot stratum indicators, and binary agentic training (L>=2)
  - Head-to-head comparison of GPQA-D vs C10_plain vs C10_native vs A3 k=50% on matched models
    against both uniform A3 k=0% and harvested EvalDash agentic targets
  - Publication-quality scatter & forest plots saved to S3 (and printed summary JSON)
"""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
import logging
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rigging.filesystem.factory import open_url
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from scipy.stats import kendalltau, rankdata, spearmanr

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.analyze_snowball_cohort")

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data"

DEC_SHORT_TO_CID = {
    "sb-dk-0921": "snowball-0921-sft",
    "sb-dk-1005": "snowball-1005-sft",
    "sb-v0.1": "snowball-v0.1",
    "sb-arm-a": "snowball-arm-a",
    "sb-v0.2": "snowball-v0.2",
}

STRATUM_ORDER = (
    "no_agentic",
    "mixed_chat_nonagentic_rlvr",
    "agentic_sft",
    "agentic_rl_merge",
)
STRATUM_LABELS = {
    "no_agentic": "L0: Chat / Think / Math-RL only (no agentic data)",
    "mixed_chat_nonagentic_rlvr": "L1: Mixed chat / non-agentic RLVR",
    "agentic_sft": "L2: Agentic SFT",
    "agentic_rl_merge": "L3: Agentic RL / merges / releases",
}
STRATUM_COLORS = {
    "no_agentic": "#d62728",
    "mixed_chat_nonagentic_rlvr": "#ff7f0e",
    "agentic_sft": "#1f77b4",
    "agentic_rl_merge": "#2ca02c",
}
STRATUM_MARKERS = {
    "no_agentic": "o",
    "mixed_chat_nonagentic_rlvr": "s",
    "agentic_sft": "^",
    "agentic_rl_merge": "D",
}
EVALDASH_AGENT_KEYS = (
    "swebench-verified",
    "tb2-recovery",
    "ot-tblite-recovery",
    "bfcl",
    "tau3-pi",
)


def spearman_and_kendall(
    x: np.ndarray,
    y: np.ndarray,
    *,
    higher_x_better: bool = True,
    n_boot: int = 10_000,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Compute Spearman rho, Kendall tau-b, and 10k-resample bootstrap 95% CIs."""
    n = len(x)
    if n < 3:
        return {"n": n, "rho": None, "rho_ci95": None, "tau": None, "tau_ci95": None, "p_rho": None, "p_tau": None}
    xs = x if higher_x_better else -x
    if float(np.std(xs)) == 0.0 or float(np.std(y)) == 0.0:
        return {"n": n, "rho": None, "rho_ci95": None, "tau": None, "tau_ci95": None, "p_rho": None, "p_tau": None}

    rho_res = spearmanr(xs, y)
    tau_res = kendalltau(xs, y, variant="b")
    rho = float(rho_res.statistic)
    tau = float(tau_res.statistic)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    xb = xs[idx]
    yb = y[idx]

    # Vectorized Spearman across all 10k bootstrap resamples
    rx = rankdata(xb, axis=1)
    ry = rankdata(yb, axis=1)
    rx = rx - rx.mean(axis=1, keepdims=True)
    ry = ry - ry.mean(axis=1, keepdims=True)
    den = np.sqrt(np.sum(rx * rx, axis=1) * np.sum(ry * ry, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        boot_rhos = np.where(den > 0.0, np.sum(rx * ry, axis=1) / den, np.nan)
    valid_rhos = boot_rhos[~np.isnan(boot_rhos)]
    rho_ci = (
        [round(float(np.percentile(valid_rhos, 2.5)), 4), round(float(np.percentile(valid_rhos, 97.5)), 4)]
        if len(valid_rhos) > 0
        else None
    )

    # Kendall tau-b bootstrap (2,000 resamples for speed while keeping <0.005 MC error)
    n_tau_boot = min(n_boot, 2000)
    boot_taus: list[float] = []
    for b in range(n_tau_boot):
        xi = xb[b]
        yi = yb[b]
        if float(np.std(xi)) == 0.0 or float(np.std(yi)) == 0.0:
            continue
        tb = float(kendalltau(xi, yi, variant="b").statistic)
        if not math.isnan(tb):
            boot_taus.append(tb)
    tau_ci = (
        [round(float(np.percentile(boot_taus, 2.5)), 4), round(float(np.percentile(boot_taus, 97.5)), 4)]
        if boot_taus
        else None
    )

    return {
        "n": n,
        "rho": round(rho, 4) if not math.isnan(rho) else None,
        "rho_ci95": rho_ci,
        "p_rho": round(float(rho_res.pvalue), 6) if not math.isnan(float(rho_res.pvalue)) else None,
        "tau": round(tau, 4) if not math.isnan(tau) else None,
        "tau_ci95": tau_ci,
        "p_tau": round(float(tau_res.pvalue), 6) if not math.isnan(float(tau_res.pvalue)) else None,
    }


def _ols_residual(vec: np.ndarray, design: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(design, vec, rcond=None)
    return vec - design @ coef


def partial_spearman(
    x: np.ndarray,
    y: np.ndarray,
    controls: np.ndarray,
    *,
    higher_x_better: bool = True,
    n_boot: int = 10_000,
    seed: int = 20270102,
) -> dict[str, Any]:
    """Rank-residualized partial Spearman correlation controlling for covariates (with bootstrap 95% CI)."""
    n = len(x)
    if n < 5:
        return {"n": n, "partial_rho": None, "ci95": None}
    xs = x if higher_x_better else -x
    if controls.ndim == 1:
        controls = controls[:, None]

    def _one(xv: np.ndarray, yv: np.ndarray, cv: np.ndarray) -> float:
        if float(np.std(xv)) == 0.0 or float(np.std(yv)) == 0.0:
            return float("nan")
        rx = rankdata(xv)
        ry = rankdata(yv)
        design = np.column_stack([np.ones(len(xv), dtype=np.float64), cv])
        ex = _ols_residual(rx, design)
        ey = _ols_residual(ry, design)
        den = float(np.sqrt(np.sum(ex * ex) * np.sum(ey * ey)))
        if den <= 1e-12:
            return float("nan")
        return float(np.sum(ex * ey) / den)

    pt = _one(xs, y, controls)
    rng = np.random.default_rng(seed)
    boot_vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        val = _one(xs[idx], y[idx], controls[idx])
        if not math.isnan(val):
            boot_vals.append(val)
    ci = (
        [round(float(np.percentile(boot_vals, 2.5)), 4), round(float(np.percentile(boot_vals, 97.5)), 4)]
        if boot_vals
        else None
    )
    return {
        "n": n,
        "partial_rho": round(pt, 4) if not math.isnan(pt) else None,
        "ci95": ci,
    }


def _read_optional_json(uri: str) -> dict[str, Any] | None:
    try:
        sp = StoragePath(uri)
        if not sp.exists():
            return None
        return json.loads(sp.read_text())
    except Exception as exc:
        logger.warning("Could not read %s: %s", uri, exc)
        return None


def is_a3_episode_infra_fail(ep: dict[str, Any]) -> bool:
    """Return True if an A3 episode failed due to infrastructure rather than the model.

    ``Rollout interrupted during attempt`` is RolloutEngine's 600s episode wall-clock
    timeout (``limits.attempt_timeout``) when the model loops or fails to finish within
    budget, which is a valid ``solved=0`` outcome. ``Rollout interrupted during model`` /
    ``setup`` / ``verifier`` / ``cleanup`` and Daytona/HTTP/connection errors are
    infrastructure failures and are strictly excluded from denominators.
    """
    err = str(ep.get("error") or "").strip()
    if not err:
        return bool(ep.get("infra_fail"))
    low = err.lower()
    if "rollout interrupted during attempt" in low:
        return False
    return any(
        tok in low
        for tok in (
            "interrupted",
            "timeout",
            "daytona",
            "sandbox",
            "machine",
            "502",
            "503",
            "504",
            "connection",
            "connecterror",
            "httpstatuserror",
            "cancelled",
        )
    )


def assemble_cohort_rows(
    manifest: dict[str, Any],
    scores_by_id: dict[str, dict[str, Any]],
    dec_by_cid: dict[str, dict[str, Any]],
    p3_models: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join manifest, EvalDash harvest, sealed Dec/Phase3 records, and newly scored JSONs."""
    rows: list[dict[str, Any]] = []
    for m in manifest["models"]:
        sid = m["short_id"]
        sc = scores_by_id.get(sid)
        dec_cid = DEC_SHORT_TO_CID.get(sid)
        dec_scores = dec_by_cid.get(dec_cid, {}) if dec_cid else {}
        p3_entry = p3_models.get(dec_cid, {}) if dec_cid else {}

        # 1. Full-length unhinted GPQA-D (strictly valid; infra failures absent/None)
        gpqa_val = None
        gpqa_source = None
        gpqa_max_tokens = None
        gpqa_length_stop_rate = None
        gpqa_h0_prob = None

        if sc and sc.get("gpqa_unhinted"):
            g = sc["gpqa_unhinted"]
            if g.get("valid_run") and g.get("accuracy_valid") is not None:
                gpqa_val = float(g["accuracy_valid"])
                gpqa_source = "cohort_unhinted"
                gpqa_max_tokens = g.get("max_tokens")
                gpqa_length_stop_rate = g.get("length_stop_rate")
            if g.get("h0_likelihood"):
                gpqa_h0_prob = g["h0_likelihood"].get("prob")

        if gpqa_val is None and m.get("harvest_gpqa_full") is not None:
            gpqa_val = float(m["harvest_gpqa_full"])
            gpqa_source = "evaldash_full"
            toks = m.get("harvest_gpqa_max_toks") or []
            gpqa_max_tokens = max(toks) if toks else None

        if gpqa_val is None and dec_scores.get("gpqa-diamond") is not None:
            raw = float(dec_scores["gpqa-diamond"])
            gpqa_val = raw / 100.0 if raw > 1.0 else raw
            gpqa_source = "december_policy"
            gpqa_max_tokens = 73728

        # 2. C10_plain and C10_native (zbits_norm; lower = better)
        c10_plain = None
        c10_native = None
        if sc and sc.get("c10_plain") and sc["c10_plain"].get("summary"):
            c10_plain = sc["c10_plain"]["summary"]["full"].get("c10_plain_zbits")
        if c10_plain is None and p3_entry.get("c10_plain_full") is not None:
            c10_plain = float(p3_entry["c10_plain_full"])

        if sc and sc.get("c10_native") and sc["c10_native"].get("summary"):
            c10_native = sc["c10_native"]["summary"]["full"].get("c10_native_zbits")

        # 3. A3 real-harness Terminus-2 (k=0% target and k=50% probe, infra errors strictly excluded)
        a3_k0 = None
        a3_k50 = None
        a3_k0_n = None
        a3_k50_n = None
        if sc and sc.get("a3_real_harness"):
            a3_doc = sc["a3_real_harness"]
            eps = a3_doc.get("episodes") or []
            if eps:
                for k_val in (0, 50):
                    sub = [ep for ep in eps if ep.get("k") == k_val]
                    valid = [ep for ep in sub if not is_a3_episode_infra_fail(ep)]
                    if sub and (len(valid) / len(sub)) >= 0.80:
                        rate = round(sum(float(ep.get("solved") or 0.0) for ep in valid) / len(valid), 5)
                        if k_val == 0:
                            a3_k0, a3_k0_n = rate, len(valid)
                        else:
                            a3_k50, a3_k50_n = rate, len(valid)
            elif a3_doc.get("by_k"):
                bk = a3_doc["by_k"]
                if "0" in bk and bk["0"].get("valid_run"):
                    a3_k0 = bk["0"].get("solve_rate_scored")
                    a3_k0_n = bk["0"].get("n_scored")
                if "50" in bk and bk["50"].get("valid_run"):
                    a3_k50 = bk["50"].get("solve_rate_scored")
                    a3_k50_n = bk["50"].get("n_scored")

        # 4. Harvested EvalDash canonical agentic targets
        ag = dict(m.get("harvest_agentic") or {})
        ag_vals = [float(ag[k]) for k in EVALDASH_AGENT_KEYS if ag.get(k) is not None]
        evaldash_agent_mean = round(float(np.mean(ag_vals)), 5) if len(ag_vals) >= 2 else None
        dec_agent6 = None
        if dec_scores.get("agent_6_mean") is not None:
            raw6 = float(dec_scores["agent_6_mean"])
            dec_agent6 = raw6 / 100.0 if raw6 > 1.0 else raw6

        gpu_hours = float(sc["timing"]["gpu_hours"]) if (sc and sc.get("timing") and sc["timing"].get("gpu_hours") is not None) else 0.0

        rows.append({
            "short_id": sid,
            "hf_repo": m["hf_repo"],
            "hf_accessible": bool(m.get("hf_accessible")),
            "stratum": m["stratum"],
            "agentic_exposure_level": int(m["agentic_exposure_level"]),
            "has_agentic_training": int(m["agentic_exposure_level"]) >= 2,
            "recipe_note": m["recipe_note"],
            "max_position_embeddings": m.get("max_position_embeddings"),
            "gpqa_d": round(gpqa_val, 5) if gpqa_val is not None else None,
            "gpqa_source": gpqa_source,
            "gpqa_max_tokens": gpqa_max_tokens,
            "gpqa_length_stop_rate": gpqa_length_stop_rate,
            "gpqa_h0_prob": gpqa_h0_prob,
            "c10_plain_zbits": round(float(c10_plain), 5) if c10_plain is not None else None,
            "c10_native_zbits": round(float(c10_native), 5) if c10_native is not None else None,
            "a3_k0": round(float(a3_k0), 5) if a3_k0 is not None else None,
            "a3_k0_n": a3_k0_n,
            "a3_k50": round(float(a3_k50), 5) if a3_k50 is not None else None,
            "a3_k50_n": a3_k50_n,
            "evaldash_swebench_verified": ag.get("swebench-verified"),
            "evaldash_tb2_recovery": ag.get("tb2-recovery"),
            "evaldash_ot_tblite_recovery": ag.get("ot-tblite-recovery"),
            "evaldash_bfcl": ag.get("bfcl"),
            "evaldash_tau3_pi": ag.get("tau3-pi"),
            "evaldash_agent_mean": evaldash_agent_mean,
            "evaldash_n_benchmarks": len(ag_vals),
            "december_agent_6_mean": round(dec_agent6, 5) if dec_agent6 is not None else None,
            "gpu_hours": round(gpu_hours, 4),
        })
    return rows


def evaluate_predictor_suite(
    rows: list[dict[str, Any]],
    target_key: str,
    *,
    matched_predictors: tuple[str, ...] | None = None,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Compute full, partial, and per-stratum correlations for all predictors against target_key."""
    predictors = (
        ("gpqa_d", True),
        ("c10_plain_zbits", False),
        ("c10_native_zbits", False),
        ("a3_k50", True),
    )

    if matched_predictors is not None:
        base_rows = [
            r for r in rows
            if r.get(target_key) is not None and all(r.get(pk) is not None for pk in matched_predictors)
        ]
    else:
        base_rows = [r for r in rows if r.get(target_key) is not None]

    out: dict[str, Any] = {"target": target_key, "n_with_target": len(base_rows), "predictors": {}}
    for pkey, higher_better in predictors:
        sub = [r for r in base_rows if r.get(pkey) is not None]
        if not sub:
            continue
        x = np.asarray([float(r[pkey]) for r in sub], dtype=np.float64)
        y = np.asarray([float(r[target_key]) for r in sub], dtype=np.float64)
        lvl = np.asarray([float(r["agentic_exposure_level"]) for r in sub], dtype=np.float64)
        binary = np.asarray([1.0 if r["has_agentic_training"] else 0.0 for r in sub], dtype=np.float64)
        onehot = np.column_stack([
            np.asarray([1.0 if r["stratum"] == s else 0.0 for r in sub], dtype=np.float64)
            for s in STRATUM_ORDER[1:]
        ])

        by_stratum: dict[str, Any] = {}
        for s in STRATUM_ORDER:
            s_rows = [r for r in sub if r["stratum"] == s]
            by_stratum[s] = spearman_and_kendall(
                np.asarray([float(r[pkey]) for r in s_rows], dtype=np.float64),
                np.asarray([float(r[target_key]) for r in s_rows], dtype=np.float64),
                higher_x_better=higher_better,
                n_boot=n_boot,
            )
        for label, pred_fn in (
            ("non_agentic_L0_L1", lambda r: not r["has_agentic_training"]),
            ("agentic_trained_L2_L3", lambda r: r["has_agentic_training"]),
        ):
            s_rows = [r for r in sub if pred_fn(r)]
            by_stratum[label] = spearman_and_kendall(
                np.asarray([float(r[pkey]) for r in s_rows], dtype=np.float64),
                np.asarray([float(r[target_key]) for r in s_rows], dtype=np.float64),
                higher_x_better=higher_better,
                n_boot=n_boot,
            )

        out["predictors"][pkey] = {
            "higher_is_better": higher_better,
            "full_cohort": spearman_and_kendall(x, y, higher_x_better=higher_better, n_boot=n_boot),
            "partial_exposure_ordinal": partial_spearman(x, y, lvl, higher_x_better=higher_better, n_boot=n_boot),
            "partial_stratum_onehot": partial_spearman(x, y, onehot, higher_x_better=higher_better, n_boot=n_boot),
            "partial_binary_agentic": partial_spearman(x, y, binary, higher_x_better=higher_better, n_boot=n_boot),
            "by_stratum": by_stratum,
        }
    return out


def _fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _fmt_rho(val: float | None) -> str:
    return f"{val:+.3f}" if val is not None else "n/a"


def make_plots(rows: list[dict[str, Any]], report: dict[str, Any]) -> dict[str, bytes]:
    """Generate the three COORD-0755 diagnostic plots as PNG bytes."""
    pngs: dict[str, bytes] = {}

    # Plot 1: GPQA-D vs Agentic Score colored by agentic-training exposure (A3 k=0% + EvalDash Agent Mean)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8))
    panels = [
        ("a3_k0", "Uniform real-harness agentic score (A3 Terminus-2 k=0%)", "matched_a3_k0"),
        ("evaldash_agent_mean", "Harvested EvalDash Agent Mean (5-benchmark)", "evaldash_agent_mean"),
    ]
    annotate_offsets = {
        "sb-math-e6-repaired": (-12, 8),
        "sb-mmlupro-e2": (-16, 8),
        "sb-mixed-rs-sft": (-42, -13),
        "sb-27t-s2-thinking": (4, 5),
        "sb-57t-s2-thinking": (4, 5),
        "sb-v0.1": (5, -3),
        "sb-v0.2": (-34, -4),
        "sb-arm-a": (-36, 4),
        "sb-dk-1005": (5, 3),
        "sb-0921-dr-doom": (5, -11),
        "sb-ota-r2egym-30": (-14, 8),
        "sb-smartie-49-s12": (-56, 5),
    }
    for ax, (tkey, ylabel, rep_key) in zip(axes, panels, strict=True):
        for s in STRATUM_ORDER:
            sub = [r for r in rows if r["stratum"] == s and r.get("gpqa_d") is not None and r.get(tkey) is not None]
            if not sub:
                continue
            xs = [100.0 * r["gpqa_d"] for r in sub]
            ys = [100.0 * r[tkey] for r in sub]
            ax.scatter(
                xs, ys,
                c=STRATUM_COLORS[s],
                marker=STRATUM_MARKERS[s],
                s=64,
                alpha=0.88,
                edgecolors="black",
                linewidths=0.5,
                label=f"{STRATUM_LABELS[s]} (n={len(sub)})",
            )
            for r, xv, yv in zip(sub, xs, ys, strict=True):
                if r["short_id"] in annotate_offsets:
                    dx, dy = annotate_offsets[r["short_id"]]
                    ax.annotate(
                        r["short_id"].removeprefix("sb-"),
                        (xv, yv),
                        xytext=(dx, dy),
                        textcoords="offset points",
                        fontsize=7.5,
                    )
        stat = report.get("suites", {}).get(rep_key, {}).get("predictors", {}).get("gpqa_d", {})
        full_rho = _fmt_rho(stat.get("full_cohort", {}).get("rho"))
        part_rho = _fmt_rho(stat.get("partial_stratum_onehot", {}).get("partial_rho"))
        l01_rho = _fmt_rho(stat.get("by_stratum", {}).get("non_agentic_L0_L1", {}).get("rho"))
        l23_rho = _fmt_rho(stat.get("by_stratum", {}).get("agentic_trained_L2_L3", {}).get("rho"))
        ax.set_title(
            f"{ylabel}\nFull rho={full_rho} | Partial|stratum={part_rho} | L0+L1={l01_rho} | L2+L3={l23_rho}",
            fontsize=9.5,
        )
        ax.set_xlabel("Full-length unhinted GPQA-Diamond (%)")
        ax.set_ylabel(f"{ylabel} (%)")
        ax.legend(loc="upper left", fontsize=7.5, framealpha=0.92)
        ax.grid(True, alpha=0.25)
    fig.suptitle("Snowball Cohort: GPQA-Diamond vs Agentic Scores by Exposure Stratum", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    pngs["snowball_cohort_gpqa_vs_agentic.png"] = _fig_to_png_bytes(fig)

    # Plot 2: 3-panel head-to-head comparison (GPQA-D vs C10_plain vs A3 k=50%) on matched A3 k=0%
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), sharey=True)
    matched_suite = report.get("suites", {}).get("matched_a3_k0", {}).get("predictors", {})
    comp_specs = [
        ("gpqa_d", "Full-length GPQA-Diamond", "GPQA-Diamond (%)", 100.0),
        ("c10_plain_zbits", "C10_plain (-zbits)", "-C10_plain (higher = better, -zbits)", -1.0),
        ("a3_k50", "A3 k=50% Probe", "A3 k=50% probe (%)", 100.0),
    ]
    for ax, (pkey, pretty, xlabel, scale) in zip(axes, comp_specs, strict=True):
        for s in STRATUM_ORDER:
            sub = [
                r for r in rows
                if r["stratum"] == s
                and r.get("a3_k0") is not None
                and r.get("gpqa_d") is not None
                and r.get("c10_plain_zbits") is not None
                and r.get("a3_k50") is not None
            ]
            if not sub:
                continue
            ax.scatter(
                [scale * float(r[pkey]) for r in sub],
                [100.0 * float(r["a3_k0"]) for r in sub],
                c=STRATUM_COLORS[s],
                marker=STRATUM_MARKERS[s],
                s=58,
                alpha=0.88,
                edgecolors="black",
                linewidths=0.5,
                label=STRATUM_LABELS[s] if pkey == "gpqa_d" else None,
            )
        pstat = matched_suite.get(pkey, {})
        ax.set_title(
            f"{pretty}\nFull rho={_fmt_rho(pstat.get('full_cohort', {}).get('rho'))} | "
            f"Partial={_fmt_rho(pstat.get('partial_stratum_onehot', {}).get('partial_rho'))}\n"
            f"L0+L1={_fmt_rho(pstat.get('by_stratum', {}).get('non_agentic_L0_L1', {}).get('rho'))} | "
            f"L2+L3={_fmt_rho(pstat.get('by_stratum', {}).get('agentic_trained_L2_L3', {}).get('rho'))}",
            fontsize=9.5,
        )
        ax.set_xlabel(xlabel)
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Uniform real-harness agentic score: A3 k=0% (%)")
    axes[0].legend(loc="upper left", fontsize=7.5, framealpha=0.92)
    fig.suptitle("Matched Snowball Cohort: GPQA-D vs C10_plain vs A3 k=50% Probe", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    pngs["snowball_cohort_predictors_comparison.png"] = _fig_to_png_bytes(fig)

    # Plot 3: 2-panel within-stratum & partial Spearman rho forest bars (A3 k=0% + EvalDash Agent Mean)
    slices = [
        ("Full cohort", lambda p: (p["full_cohort"]["rho"], p["full_cohort"]["rho_ci95"])),
        ("Partial | stratum", lambda p: (p["partial_stratum_onehot"]["partial_rho"], p["partial_stratum_onehot"]["ci95"])),
        ("L0: No agentic", lambda p: (p["by_stratum"]["no_agentic"]["rho"], p["by_stratum"]["no_agentic"]["rho_ci95"])),
        ("L1: Mixed/RLVR", lambda p: (p["by_stratum"]["mixed_chat_nonagentic_rlvr"]["rho"], p["by_stratum"]["mixed_chat_nonagentic_rlvr"]["rho_ci95"])),
        ("L0+L1: Non-agentic", lambda p: (p["by_stratum"]["non_agentic_L0_L1"]["rho"], p["by_stratum"]["non_agentic_L0_L1"]["rho_ci95"])),
        ("L2: Agentic SFT", lambda p: (p["by_stratum"]["agentic_sft"]["rho"], p["by_stratum"]["agentic_sft"]["rho_ci95"])),
        ("L3: Agentic RL", lambda p: (p["by_stratum"]["agentic_rl_merge"]["rho"], p["by_stratum"]["agentic_rl_merge"]["rho_ci95"])),
        ("L2+L3: Agentic", lambda p: (p["by_stratum"]["agentic_trained_L2_L3"]["rho"], p["by_stratum"]["agentic_trained_L2_L3"]["rho_ci95"])),
    ]
    pred_plot = [
        ("gpqa_d", "GPQA-D", "#d62728"),
        ("c10_plain_zbits", "C10_plain", "#1f77b4"),
        ("c10_native_zbits", "C10_native", "#9467bd"),
        ("a3_k50", "A3 k=50%", "#2ca02c"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.4), sharey=True)
    y_pos = np.arange(len(slices))
    width = 0.19
    forest_panels = [
        ("matched_a3_k0", "Target: Uniform A3 k=0% (matched models)"),
        ("evaldash_agent_mean", "Target: Harvested EvalDash Agent Mean"),
    ]
    for ax_idx, (ax, (suite_key, title)) in enumerate(zip(axes, forest_panels, strict=True)):
        suite_preds = report.get("suites", {}).get(suite_key, {}).get("predictors", {})
        for pi, (pkey, label, col) in enumerate(pred_plot):
            pstat = suite_preds.get(pkey)
            if not pstat:
                continue
            vals = []
            err_lo = []
            err_hi = []
            for _, fn in slices:
                v, ci = fn(pstat)
                if v is None:
                    vals.append(0.0)
                    err_lo.append(0.0)
                    err_hi.append(0.0)
                else:
                    vals.append(v)
                    if ci is not None:
                        err_lo.append(max(0.0, v - ci[0]))
                        err_hi.append(max(0.0, ci[1] - v))
                    else:
                        err_lo.append(0.0)
                        err_hi.append(0.0)
            offset = (pi - 1.5) * width
            ax.barh(
                y_pos + offset,
                vals,
                height=width,
                color=col,
                alpha=0.85,
                label=label if ax_idx == 0 else None,
                xerr=[err_lo, err_hi],
                capsize=2.2,
            )
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_xlim(-1.05, 1.05)
        ax.set_xlabel("Spearman rho (with 95% bootstrap CI)")
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="x", alpha=0.25)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([s[0] for s in slices])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, frameon=True, fontsize=9.5)
    fig.suptitle("Predictor Rank Correlations Across Full, Partial, and Per-Stratum Snowball Slices", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    pngs["snowball_cohort_stratum_correlations.png"] = _fig_to_png_bytes(fig)

    return pngs


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze COORD-0755 Snowball cohort (#193).")
    ap.add_argument("--manifest-path", required=True)
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--figures-dir", required=True)
    ap.add_argument("--print-json", action="store_true")
    args = ap.parse_args()

    configure_coreweave_s3()
    with open_url(args.manifest_path, "r") as f:
        manifest = json.load(f)

    dec_doc = json.loads((DATA_DIR / "december_scores.json").read_text())
    dec_by_cid = {c["id"]: dict(c.get("scores") or {}) for c in dec_doc.get("checkpoints", [])}
    p3_doc = json.loads((DATA_DIR / "phase3_report.json").read_text())
    p3_models = dict(p3_doc.get("models") or {})

    scores_by_id: dict[str, dict[str, Any]] = {}
    for m in manifest["models"]:
        sid = m["short_id"]
        uri = prefix_join(args.scores_dir, f"{sid}.json")
        doc = _read_optional_json(uri)
        if doc is not None:
            scores_by_id[sid] = doc

    rows = assemble_cohort_rows(manifest, scores_by_id, dec_by_cid, p3_models)
    hf_rows = [r for r in rows if r["hf_accessible"]]
    total_gpu_hours = round(sum(r["gpu_hours"] for r in hf_rows), 3)

    suites = {
        "matched_a3_k0": evaluate_predictor_suite(
            hf_rows, "a3_k0", matched_predictors=("gpqa_d", "c10_plain_zbits", "a3_k50")
        ),
        "all_a3_k0": evaluate_predictor_suite(hf_rows, "a3_k0"),
        "evaldash_agent_mean": evaluate_predictor_suite(hf_rows, "evaldash_agent_mean"),
        "evaldash_swebench_verified": evaluate_predictor_suite(hf_rows, "evaldash_swebench_verified"),
        "evaldash_tb2_recovery": evaluate_predictor_suite(hf_rows, "evaldash_tb2_recovery"),
        "evaldash_ot_tblite_recovery": evaluate_predictor_suite(hf_rows, "evaldash_ot_tblite_recovery"),
        "evaldash_bfcl": evaluate_predictor_suite(hf_rows, "evaldash_bfcl"),
        "evaldash_tau3_pi": evaluate_predictor_suite(hf_rows, "evaldash_tau3_pi"),
        "sensitivity_ge60k_gpqa_a3_k0": evaluate_predictor_suite(
            [r for r in hf_rows if (r.get("gpqa_max_tokens") or 0) >= 60000],
            "a3_k0",
            matched_predictors=("gpqa_d", "c10_plain_zbits", "a3_k50"),
        ),
    }

    stratum_summary: dict[str, Any] = {}
    for s in STRATUM_ORDER:
        sub = [r for r in hf_rows if r["stratum"] == s]
        gpqas = [r["gpqa_d"] for r in sub if r["gpqa_d"] is not None]
        a3s = [r["a3_k0"] for r in sub if r["a3_k0"] is not None]
        swes = [r["evaldash_swebench_verified"] for r in sub if r["evaldash_swebench_verified"] is not None]
        c10ps = [r["c10_plain_zbits"] for r in sub if r["c10_plain_zbits"] is not None]
        stratum_summary[s] = {
            "n_models": len(sub),
            "n_gpqa": len(gpqas),
            "n_a3_k0": len(a3s),
            "n_c10_plain": len(c10ps),
            "mean_gpqa_d": round(float(np.mean(gpqas)), 4) if gpqas else None,
            "mean_a3_k0": round(float(np.mean(a3s)), 4) if a3s else None,
            "mean_swebench_verified": round(float(np.mean(swes)), 4) if swes else None,
            "mean_c10_plain_zbits": round(float(np.mean(c10ps)), 4) if c10ps else None,
        }

    report: dict[str, Any] = {
        "version": "snowball_cohort_analysis_v1",
        "n_manifest_total": len(rows),
        "n_hf_verified": len(hf_rows),
        "n_scored_jsons": len(scores_by_id),
        "total_h100_hours": total_gpu_hours,
        "stratum_summary": stratum_summary,
        "suites": suites,
        "models": hf_rows,
    }

    with open_url(args.output_json, "w") as f:
        json.dump(report, f, indent=2)

    pngs = make_plots(hf_rows, report)
    for fname, raw in pngs.items():
        StoragePath(prefix_join(args.figures_dir, fname)).write_bytes(raw)
        logger.info("Wrote figure %s (%d bytes)", prefix_join(args.figures_dir, fname), len(raw))

    if args.print_json:
        print("SNOWBALL_COHORT_REPORT_JSON_BEGIN")
        print(json.dumps(report))
        print("SNOWBALL_COHORT_REPORT_JSON_END")
        for fname, raw in pngs.items():
            print(f"SNOWBALL_COHORT_PNG_BEGIN {fname}")
            print(base64.b64encode(raw).decode("ascii"))
            print(f"SNOWBALL_COHORT_PNG_END {fname}")


if __name__ == "__main__":
    main()
