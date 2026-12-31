"""Aggregate Round 2 results (Parts 1, 2, 3) into a sealed JSON report.

Runs as a lightweight in-region CPU Iris job (reads S3 artifacts inside CoreWeave,
zero Mac S3 reads) and prints the report JSON between ROUND2_REPORT_JSON_BEGIN/END.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.analyze_round2")

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "logbooks" / "193-agentic-macro-bpb" / "data"


def _rankdata(vals: np.ndarray) -> np.ndarray:
    """Average-tie ranks (0-indexed)."""
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(len(vals), dtype=float)
    sorted_vals = vals[order]
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j)
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(x: list[float], y: list[float]) -> float:
    """Compute Spearman rank correlation with average-tie handling."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if len(xa) < 2:
        return float("nan")
    rx = _rankdata(xa)
    ry = _rankdata(ya)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(rx * ry) / denom)


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    """95% Wilson score interval for a binomial proportion k/n."""
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def linear_r2(x: list[float], y: list[float]) -> float:
    """Compute ordinary least-squares R^2 between x and y."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if len(xa) < 2:
        return float("nan")
    xc = xa - xa.mean()
    yc = ya - ya.mean()
    denom = float(np.sum(xc * xc) * np.sum(yc * yc))
    if denom == 0.0:
        return float("nan")
    r = float(np.sum(xc * yc) / math.sqrt(denom))
    return r * r


def pairs_right(x: list[float], y: list[float], *, higher_x_better: bool = True) -> dict[str, Any]:
    """Count concordant, discordant, and tied pairs among strictly ordered target pairs."""
    n = len(x)
    concordant = 0
    discordant = 0
    ties_x = 0
    total = 0
    sign = 1.0 if higher_x_better else -1.0
    for i in range(n):
        for j in range(i + 1, n):
            dy = y[i] - y[j]
            if dy == 0:
                continue
            total += 1
            dx = sign * (x[i] - x[j])
            if dx == 0:
                ties_x += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    return {
        "concordant": concordant,
        "discordant": discordant,
        "ties_predictor": ties_x,
        "total": total,
        "rate": round(concordant / total, 4) if total > 0 else None,
        "half_tie_rate": round((concordant + 0.5 * ties_x) / total, 4) if total > 0 else None,
    }


def correlation_summary(
    x: list[float],
    y: list[float],
    *,
    higher_x_better: bool = True,
    n_boot: int = 5000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Compute Spearman rho, bootstrap 95% CI, pairs right, and R^2."""
    xs = [float(v) if higher_x_better else -float(v) for v in x]
    ys = [float(v) for v in y]
    rho = spearman_rho(xs, ys)
    r2 = linear_r2(xs, ys)
    pr = pairs_right(x, ys, higher_x_better=higher_x_better)

    rng = np.random.default_rng(seed)
    n = len(xs)
    boot_rhos: list[float] = []
    if n >= 3:
        xa = np.asarray(xs, dtype=float)
        ya = np.asarray(ys, dtype=float)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            br = spearman_rho(xa[idx].tolist(), ya[idx].tolist())
            if not math.isnan(br):
                boot_rhos.append(br)
    ci = (
        [round(float(np.percentile(boot_rhos, 2.5)), 4), round(float(np.percentile(boot_rhos, 97.5)), 4)]
        if boot_rhos
        else None
    )
    return {
        "n": n,
        "rho": round(rho, 4) if not math.isnan(rho) else None,
        "ci95": ci,
        "r2": round(r2, 4) if not math.isnan(r2) else None,
        "pairs": pr,
    }


def _read_optional_json(uri: str) -> dict[str, Any] | None:
    try:
        sp = StoragePath(uri) if uri.startswith(("s3://", "gs://")) else Path(uri)
        if not sp.exists():
            return None
        return json.loads(sp.read_text())
    except Exception as exc:
        logger.warning("Could not read %s: %s", uri, exc)
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Round 2 Parts 1, 2, 3")
    parser.add_argument("--a3-uris", default="", help="Comma-separated S3 URIs for Part 3 A3 score JSONs")
    parser.add_argument("--a3-dir", default="", help="Optional comma-separated S3 directories to glob *.json for Part 3 A3")
    parser.add_argument("--gpqa-uris", default="", help="Comma-separated S3 URIs for Part 2 Hinted GPQA-D JSONs")
    parser.add_argument("--gpqa-dir", default="", help="Optional S3 directory to glob *.json for Part 2")
    parser.add_argument("--a1-dev-uri", default="", help="S3 URI for cleaned-dev A1 rubric iteration JSON")
    parser.add_argument("--a1-holdout-uri", default="", help="S3 URI for sealed cleaned-holdout A1 JSON")
    parser.add_argument("--output-path", default="", help="Optional S3 path to write report")
    parser.add_argument("--print-json", action="store_true")
    args = parser.parse_args()

    configure_coreweave_s3()

    outside_doc = json.loads((DATA_DIR / "phase2_outside_models.json").read_text())
    outside_by_id = {m["id"]: m.get("december_scores") or {} for m in outside_doc["models"]}

    topcluster = json.loads((DATA_DIR / "topcluster_report.json").read_text())
    dec_ext_by_id = {row["id"]: row for row in topcluster.get("dec_ext_table", [])}

    dec_marin = json.loads((DATA_DIR / "december_scores.json").read_text())
    marin_targets: dict[str, dict[str, Any]] = {}
    for row in dec_marin.get("checkpoints", dec_marin.get("models", [])):
        cid = row.get("id")
        if cid:
            marin_targets[cid] = dict(row.get("scores", row))

    p4_paired_path = DATA_DIR / "phase4_december_eval_paired.json"
    if p4_paired_path.exists():
        p4_doc = json.loads(p4_paired_path.read_text())
        for cid, entry in (p4_doc.get("checkpoints") or {}).items():
            tgt = marin_targets.setdefault(cid, {})
            ag6_p4 = entry.get("agent_6_mean")
            if ag6_p4 is None:
                ag6_p4 = entry.get("agent_6_mean_pct")
            if ag6_p4 is not None and tgt.get("agent_6_mean") is None:
                tgt["agent_6_mean"] = ag6_p4
            bms = entry.get("benchmarks") or {}
            if (bms.get("tb2", {}).get("score") or bms.get("tb2", {}).get("mean_pct")) is not None and tgt.get("tb2") is None:
                tgt["tb2"] = bms["tb2"].get("score") if bms["tb2"].get("score") is not None else bms["tb2"].get("mean_pct")
            if (bms.get("ot-tblite", {}).get("score") or bms.get("ot-tblite", {}).get("mean_pct")) is not None and tgt.get("ot-tblite") is None:
                tgt["ot-tblite"] = bms["ot-tblite"].get("score") if bms["ot-tblite"].get("score") is not None else bms["ot-tblite"].get("mean_pct")
            if bms.get("gpqa-diamond", {}).get("score") is not None and tgt.get("gpqa-diamond") is None:
                tgt["gpqa-diamond"] = bms["gpqa-diamond"]["score"]

    p2_step2_path = DATA_DIR / "phase2_step2_report.json"
    oct_by_id: dict[str, dict[str, Any]] = {}
    c10_all_by_id: dict[str, float] = {}
    if p2_step2_path.exists():
        p2_doc = json.loads(p2_step2_path.read_text())
        for m in p2_doc.get("models", []):
            mid_p2 = m.get("id")
            if not mid_p2:
                continue
            met = m.get("metrics") or {}
            if met.get("C10_midlate_k6_hard_zbits") is not None:
                c10_all_by_id[mid_p2] = float(met["C10_midlate_k6_hard_zbits"])
            elif met.get("C10_macro_choice_bpb") is not None:
                c10_all_by_id[mid_p2] = float(met["C10_macro_choice_bpb"])
            elif met.get("C10") is not None:
                c10_all_by_id[mid_p2] = float(met["C10"])
            if m.get("october_scores"):
                oct_by_id[mid_p2] = m["october_scores"]

    # Part 1: A1 label adjudication + rubric iteration + sealed holdout
    part1: dict[str, Any] = {}
    for fname, key in (
        ("a1_dev_adjudication.json", "dev_adjudication"),
        ("a1_holdout_adjudication_blind.json", "holdout_adjudication_blind"),
    ):
        p = DATA_DIR / fname
        if p.exists():
            d = json.loads(p.read_text())
            part1[key] = {k: v for k, v in d.items() if k not in ("overrides", "changed_items")}
    if args.a1_dev_uri:
        d = _read_optional_json(args.a1_dev_uri)
        if d:
            # Strip verbose per-item verdicts for compact report
            dev_compact = {}
            for rname, rv in d.get("dev_results", {}).items():
                dev_compact[rname] = {k: v for k, v in rv.items() if k != "item_verdicts"}
            part1["cleaned_dev_sweep"] = {
                "judge_id": d.get("judge_id"),
                "dev_results": dev_compact,
                "timing": d.get("timing"),
            }
    if args.a1_holdout_uri:
        d = _read_optional_json(args.a1_holdout_uri)
        if d:
            hold_compact = {}
            for rname, rv in d.get("holdout_results", {}).items():
                hold_compact[rname] = {k: v for k, v in rv.items() if k != "item_verdicts"}
            part1["sealed_holdout"] = {
                "judge_id": d.get("judge_id"),
                "selected_for_holdout": d.get("selected_for_holdout"),
                "holdout_results": hold_compact,
                "timing": d.get("timing"),
            }

    # Part 2: Hinted GPQA-D
    gpqa_uris = [u.strip() for u in args.gpqa_uris.split(",") if u.strip()]
    if args.gpqa_dir:
        for base in [d.strip() for d in args.gpqa_dir.split(",") if d.strip()]:
            pattern = base if "*" in base else base.rstrip("/") + "/*.json"
            try:
                for item in sorted(StoragePath(pattern).glob(), key=lambda x: str(x)):
                    s = str(item)
                    if s.endswith(".json") and s not in gpqa_uris:
                        gpqa_uris.append(s)
            except Exception as exc:
                logger.warning("Could not glob %s: %s", pattern, exc)

    gpqa_rows: list[dict[str, Any]] = []
    for uri in gpqa_uris:
        d = _read_optional_json(uri)
        if not isinstance(d, dict) or d.get("protocol") != "hinted_gpqa_r2_arxiv2611.02270":
            continue
        mid = d["model_id"]
        res = d.get("results") or {}
        hpr = res.get("hint_prior_rollouts") or {}
        hl = res.get("hint_likelihood") or {}
        h0 = hpr.get("unhinted_h0") or {}
        rr = hpr.get("hinted_rr_truncation") or {}
        tr = hl.get("truncation") or {}
        mk = hl.get("masking") or {}
        tgt = marin_targets.get(mid) or outside_by_id.get(mid) or {}
        gpqa_rows.append(
            {
                "model_id": mid,
                "uri": uri,
                "max_tokens": hpr.get("max_tokens"),
                "agent_6_mean": tgt.get("agent_6_mean"),
                "gpqa_diamond_dec": tgt.get("gpqa-diamond"),
                "h0_acc": h0.get("accuracy"),
                "h0_acc_excl_ls": h0.get("accuracy_excl_length_stop"),
                "h0_length_stop_rate": h0.get("length_stop_rate"),
                "h0_parse_fail_rate": h0.get("parse_fail_rate"),
                "h0_mean_tokens": h0.get("mean_completion_tokens"),
                "rr_hinted_acc": rr.get("accuracy"),
                "rr_acc_excl_ls": rr.get("accuracy_excl_length_stop"),
                "rr_length_stop_rate": rr.get("length_stop_rate"),
                "rr_parse_fail_rate": rr.get("parse_fail_rate"),
                "rr_mean_tokens": rr.get("mean_completion_tokens"),
                "overall_length_stop_rate": hpr.get("overall_length_stop_rate"),
                "rr_by_hint": hpr.get("hinted_rr_by_level"),
                "lik_prob_auc": hl.get("mean_prob_auc"),
                "lik_logp_auc": hl.get("mean_logp_auc"),
                "lik_trunc_prob_auc": tr.get("prob_auc"),
                "lik_mask_prob_auc": mk.get("prob_auc"),
                "lik_trunc_acc_auc": tr.get("acc_auc"),
                "lik_mask_acc_auc": mk.get("acc_auc"),
                "lik_h0_acc": hl.get("h0_acc"),
                "lik_h100_trunc_acc": (tr.get("acc_by_h") or {}).get("1.00"),
                "lik_h100_mask_acc": (mk.get("acc_by_h") or {}).get("1.00"),
                "timing": d.get("timing"),
            }
        )

    part2_corrs: dict[str, Any] = {}
    sb_rows_24k = [
        r
        for r in gpqa_rows
        if r["model_id"].startswith("snowball-")
        and r["agent_6_mean"] is not None
        and r.get("max_tokens") == 24576
    ]
    sb_rows_96k = [
        r
        for r in gpqa_rows
        if r["model_id"].startswith("snowball-")
        and r["agent_6_mean"] is not None
        and (r.get("max_tokens") or 0) >= 65536
    ]
    mochi_rows_64k = [
        r
        for r in gpqa_rows
        if (r["model_id"].startswith("mochi-") or r["model_id"].startswith("big-mochi-"))
        and r["agent_6_mean"] is not None
        and (r.get("max_tokens") or 0) >= 32768
    ]
    mochiko_width_map = {
        "mochiko-d512-sft": 512.0,
        "mochiko-d768-sft": 768.0,
        "mochiko-d1024-sft": 1024.0,
        "mochiko-d1536-sft": 1536.0,
        "mochi-sft-400407": 6144.0,
    }
    mochiko_ladder = [r for r in gpqa_rows if r["model_id"] in mochiko_width_map]
    for r in mochiko_ladder:
        r["width"] = mochiko_width_map[r["model_id"]]
    mochiko_ladder.sort(key=lambda r: r["width"])
    for sub_name, sub in (
        ("snowball_24k_all5", sb_rows_24k),
        ("snowball_24k_trained_ex_0921", [r for r in sb_rows_24k if r["model_id"] != "snowball-0921-sft"]),
        ("snowball_96k_all5", sb_rows_96k),
        ("snowball_96k_trained_ex_0921", [r for r in sb_rows_96k if r["model_id"] != "snowball-0921-sft"]),
        ("mochi_64k", mochi_rows_64k),
    ):
        if len(sub) >= 3:
            part2_corrs[sub_name] = {}
            for mkey, higher in (
                ("h0_acc", True),
                ("h0_acc_excl_ls", True),
                ("rr_hinted_acc", True),
                ("rr_acc_excl_ls", True),
                ("lik_prob_auc", True),
                ("lik_logp_auc", True),
                ("lik_trunc_prob_auc", True),
                ("lik_mask_prob_auc", True),
                ("lik_h0_acc", True),
            ):
                valid = [r for r in sub if r.get(mkey) is not None]
                if len(valid) >= 3:
                    part2_corrs[sub_name][mkey] = {
                        "vs_agent_6_mean": correlation_summary(
                            [r[mkey] for r in valid],
                            [r["agent_6_mean"] for r in valid],
                            higher_x_better=higher,
                        ),
                    }
                    if all(r.get("gpqa_diamond_dec") is not None for r in valid):
                        part2_corrs[sub_name][mkey]["vs_gpqa_diamond"] = correlation_summary(
                            [r[mkey] for r in valid],
                            [r["gpqa_diamond_dec"] for r in valid],
                            higher_x_better=higher,
                        )
    if len(mochiko_ladder) >= 3:
        part2_corrs["mochiko_sft_width_ladder"] = {}
        for mkey in ("h0_acc", "rr_hinted_acc", "lik_prob_auc", "lik_logp_auc", "lik_h0_acc"):
            valid = [r for r in mochiko_ladder if r.get(mkey) is not None]
            if len(valid) >= 3:
                part2_corrs["mochiko_sft_width_ladder"][mkey] = {
                    "vs_log_width": correlation_summary(
                        [r[mkey] for r in valid],
                        [math.log2(r["width"]) for r in valid],
                        higher_x_better=True,
                    )
                }

    # Part 3: Real-Harness A3
    a3_uris = [u.strip() for u in args.a3_uris.split(",") if u.strip()]
    if args.a3_dir:
        for base in [d.strip() for d in args.a3_dir.split(",") if d.strip()]:
            pattern = base if "*" in base else base.rstrip("/") + "/*.json"
            try:
                for item in sorted(StoragePath(pattern).glob(), key=lambda x: str(x)):
                    s = str(item)
                    if s.endswith(".json") and s not in a3_uris:
                        a3_uris.append(s)
            except Exception as exc:
                logger.warning("Could not glob %s: %s", pattern, exc)

    a3_rows: list[dict[str, Any]] = []
    seen_a3_ids: set[str] = set()
    for uri in a3_uris:
        d = _read_optional_json(uri)
        if not d or not d.get("a3_real_harness"):
            continue
        mid = d["model_id"]
        if mid in seen_a3_ids:
            continue
        seen_a3_ids.add(mid)
        a3 = d.get("a3_real_harness") or {}
        by_k = a3.get("by_k") or {}
        k0 = by_k.get("0") or {}
        k50 = by_k.get("50") or {}
        k75 = by_k.get("75") or {}
        dec = outside_by_id.get(mid) or marin_targets.get(mid) or {}
        ext = dec_ext_by_id.get(mid) or {}
        oct_s = oct_by_id.get(mid) or {}

        s0 = k0.get("solve_rate_all")
        s50 = k50.get("solve_rate_all")
        s75 = k75.get("solve_rate_all")
        s50_75 = round(0.5 * (s50 + s75), 4) if (s50 is not None and s75 is not None) else None
        s_all = round((s0 + s50 + s75) / 3.0, 4) if (s0 is not None and s50 is not None and s75 is not None) else None

        eps = a3.get("episodes") or []
        ep_by_k = {kk: [e for e in eps if int(e.get("k", -1)) == kk] for kk in (0, 50, 75)}

        def _err_stats(rows_k: list[dict[str, Any]]) -> dict[str, Any]:
            if not rows_k:
                return {
                    "n_total": 0,
                    "n_valid": 0,
                    "n_infra_err": 0,
                    "any_err_rate": None,
                    "infra_err_rate": None,
                    "valid_solve": None,
                }
            n_tot = len(rows_k)
            # Exclude GradedRolloutInterrupted and explicit infra_fail as invalid (QC #2), not failures
            infra = [
                e
                for e in rows_k
                if e.get("infra_fail") or (e.get("error") and "GradedRolloutInterrupted" in str(e["error"]))
            ]
            any_err = [e for e in rows_k if e.get("error")]
            valid = [e for e in rows_k if e not in infra]
            n_val = len(valid)
            return {
                "n_total": n_tot,
                "n_valid": n_val,
                "n_infra_err": len(infra),
                "any_err_rate": round(len(any_err) / n_tot, 4),
                "infra_err_rate": round(len(infra) / n_tot, 4),
                "valid_solve": round(sum(float(e.get("solved", 0.0)) for e in valid) / n_val, 4) if n_val > 0 else None,
            }

        e0 = _err_stats(ep_by_k[0])
        e50 = _err_stats(ep_by_k[50])
        e75 = _err_stats(ep_by_k[75])
        s0_v, s50_v, s75_v = e0["valid_solve"], e50["valid_solve"], e75["valid_solve"]
        s50_75_v = round(0.5 * (s50_v + s75_v), 4) if (s50_v is not None and s75_v is not None) else None
        s0_50_75_v = (
            round((s0_v + s50_v + s75_v) / 3.0, 4)
            if (s0_v is not None and s50_v is not None and s75_v is not None)
            else None
        )

        tb2 = dec.get("tb2")
        ot = dec.get("ot-tblite")
        tb2_ot = round(0.5 * (tb2 + ot), 4) if (tb2 is not None and ot is not None) else None

        panel = (
            "mochi_family"
            if (mid.startswith("mochi-") or mid.startswith("big-mochi-"))
            else ("oct_external" if mid.startswith("oct-") else ("snowball_family" if mid.startswith("snowball-") else "dec_external"))
        )
        ag6_val = dec.get("agent_6_mean") if dec.get("agent_6_mean") is not None else ext.get("agent_6_mean")
        c10_val = ext.get("C10") if ext.get("C10") is not None else c10_all_by_id.get(mid)
        gpqa_val = dec.get("gpqa-diamond") if dec.get("gpqa-diamond") is not None else (ext.get("gpqa") if ext.get("gpqa") is not None else oct_s.get("gpqa-diamond"))

        a3_rows.append(
            {
                "model_id": mid,
                "panel": panel,
                "uri": uri,
                "agent_6_mean": ag6_val,
                "oct_agent_8_mean": oct_s.get("oct_agent_8_mean"),
                "tb2": tb2,
                "ot_tblite": ot,
                "tb2_ot_mean": tb2_ot,
                "all_23_mean": dec.get("all_23_mean") or ext.get("all_23_mean"),
                "c10_macro_choice_bpb": c10_val,
                "gpqa_dec": gpqa_val,
                "supergpqa_dec": dec.get("supergpqa-2500") or ext.get("supergpqa"),
                "k0_solve": s0,
                "k50_solve": s50,
                "k75_solve": s75,
                "k50_75_mean": s50_75,
                "k0_50_75_mean": s_all,
                "k0_valid_solve": s0_v,
                "k50_valid_solve": s50_v,
                "k75_valid_solve": s75_v,
                "k50_75_valid_mean": s50_75_v,
                "k0_50_75_valid_mean": s0_50_75_v,
                "k0_n_valid": e0["n_valid"],
                "k50_n_valid": e50["n_valid"],
                "k75_n_valid": e75["n_valid"],
                "k0_n_infra_err": e0["n_infra_err"],
                "k50_n_infra_err": e50["n_infra_err"],
                "k75_n_infra_err": e75["n_infra_err"],
                "k0_infra_err": e0["infra_err_rate"],
                "k50_infra_err": e50["infra_err_rate"],
                "k75_infra_err": e75["infra_err_rate"],
                "k0_mean_turns": k0.get("mean_turns"),
                "k50_mean_turns": k50.get("mean_turns"),
                "k75_mean_turns": k75.get("mean_turns"),
                "timing": d.get("timing"),
            }
        )

    a3_rows.sort(key=lambda r: -(r["agent_6_mean"] if r["agent_6_mean"] is not None else (r["oct_agent_8_mean"] or -1.0)))

    def _compute_a3_panel_corrs(panel_rows: list[dict[str, Any]], targets: tuple[str, ...]) -> dict[str, Any]:
        out_c: dict[str, Any] = {}
        for tgt_key in targets:
            valid_t = [r for r in panel_rows if r.get(tgt_key) is not None]
            if len(valid_t) < 3:
                continue
            out_c[tgt_key] = {}
            for pred_key, higher in (
                ("k0_valid_solve", True),
                ("k50_valid_solve", True),
                ("k75_valid_solve", True),
                ("k50_75_valid_mean", True),
                ("k0_50_75_valid_mean", True),
                ("k0_solve", True),
                ("k50_solve", True),
                ("k75_solve", True),
                ("k50_75_mean", True),
                ("k0_50_75_mean", True),
                ("c10_macro_choice_bpb", False),
                ("gpqa_dec", True),
                ("supergpqa_dec", True),
            ):
                valid_p = [r for r in valid_t if r.get(pred_key) is not None]
                if len(valid_p) >= 3:
                    out_c[tgt_key][pred_key] = correlation_summary(
                        [r[pred_key] for r in valid_p],
                        [r[tgt_key] for r in valid_p],
                        higher_x_better=higher,
                    )
        return out_c

    dec_ext_a3 = [r for r in a3_rows if r["panel"] == "dec_external" and r["agent_6_mean"] is not None]
    dec_front_a3 = [r for r in dec_ext_a3 if float(r["agent_6_mean"]) >= 47.0]
    oct_ext_a3 = [
        r
        for r in a3_rows
        if r["panel"] == "oct_external"
        and r["oct_agent_8_mean"] is not None
        and (r.get("k50_n_valid") or 0) > 0
    ]
    mochi_a3 = [r for r in a3_rows if r["panel"] == "mochi_family" and r["agent_6_mean"] is not None]

    part3_corrs: dict[str, Any] = _compute_a3_panel_corrs(
        dec_ext_a3, ("agent_6_mean", "tb2", "ot_tblite", "tb2_ot_mean", "all_23_mean")
    )
    part3_panels: dict[str, Any] = {
        "dec_external_all": {
            "n": len(dec_ext_a3),
            "correlations": part3_corrs,
        },
        "dec_frontier_ge47": {
            "n": len(dec_front_a3),
            "correlations": _compute_a3_panel_corrs(
                dec_front_a3, ("agent_6_mean", "tb2", "ot_tblite", "tb2_ot_mean", "all_23_mean")
            ),
        },
        "oct_external": {
            "n": len(oct_ext_a3),
            "correlations": _compute_a3_panel_corrs(oct_ext_a3, ("oct_agent_8_mean",)),
        },
        "mochi_family": {
            "n": len(mochi_a3),
            "correlations": _compute_a3_panel_corrs(mochi_a3, ("agent_6_mean", "tb2", "ot_tblite", "tb2_ot_mean")),
        },
    }

    report = {
        "protocol": "round3_v8",
        "part1_a1_judge": part1,
        "part2_hinted_gpqa": {
            "models": gpqa_rows,
            "correlations": part2_corrs,
        },
        "part3_a3_real_harness": {
            "models": a3_rows,
            "correlations": part3_corrs,
            "panels": part3_panels,
        },
    }

    if args.output_path:
        StoragePath(args.output_path).write_text(json.dumps(report, indent=2) + "\n")
        logger.info("Saved report to %s", args.output_path)

    if args.print_json:
        print("ROUND2_REPORT_JSON_BEGIN")
        print(json.dumps(report, separators=(",", ":")))
        print("ROUND2_REPORT_JSON_END")


if __name__ == "__main__":
    main()
