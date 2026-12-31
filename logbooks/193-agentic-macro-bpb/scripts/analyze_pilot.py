# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Analyze COORD-1930-USER-pilotgo pilot scores (#193) with pre-specified top-cluster tests.

Reads the 21 pilot score JSONs from the 3 regional CoreWeave S3 buckets (or a local dir)
and produces a sealed JSON report (`data/pilot_report.json`) covering:
  1. Budget accounting (exact measured GPU-hours by cluster/wave/model vs 40 GPU-hr cap)
  2. Part 1: A1 judge calibration (false-accept rate vs <=5% gate, true-accept vs >=85%)
  3. Part 2: Chained pivots + Interface B1/B2 on Dec frontier (n=8), Mochiko SFT (d512-d1536),
             Mochi (n=4), and Snowball bonus bridge (n=5) — with pre-specified top-cluster tests
  4. Part 3 (F): Hinted GPQA-Diamond (masking + answer-redacted truncation AUC) on
                 Snowball (n=5 & trained n=4) and Mochi (n=4) vs unhinted GPQA-D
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
from rigging.filesystem.storage_path import StoragePath

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_topcluster import eval_predictor

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data"

DEC_FRONTIER_IDS = [
    "inkling-2-small",
    "glm-5.3-flash",
    "mistral-large-4-1t-a52b",
    "beam-1.0-501b-a23b-nvfp4",
    "qwen3.8-27b",
    "k2-horizon-375b-a23b",
    "muse-glimmer-30b",
    "nvidia-nemotron-3.5-super-vl-120b-a12b-bf16",
]
MOCHIKO_SFT_IDS = [
    "mochiko-d512-sft",
    "mochiko-d768-sft",
    "mochiko-d1024-sft",
    "mochiko-d1536-sft",
]
MOCHI_IDS = [
    "mochi-sft-400407",
    "mochi-launch28",
    "mochi-launch27",
    "mochi-sft2-404731",
]
SNOWBALL_IDS = [
    "snowball-0921-sft",
    "snowball-1005-sft",
    "snowball-v0.1",
    "snowball-arm-a",
    "snowball-v0.2",
]
ALL_PILOT_IDS = DEC_FRONTIER_IDS + MOCHIKO_SFT_IDS + MOCHI_IDS + SNOWBALL_IDS

# Expected regional bucket per model (matches launch_pilot_fleet.py)
MODEL_BUCKET = {
    **{m: "marin-rno2a" for m in ["qwen3.8-27b", "muse-glimmer-30b", "nvidia-nemotron-3.5-super-vl-120b-a12b-bf16", *SNOWBALL_IDS]},
    **{m: "marin-us-east-02a" for m in MOCHIKO_SFT_IDS},
    **{m: "marin-us-east-08a" for m in [*MOCHI_IDS, "inkling-2-small", "glm-5.3-flash", "beam-1.0-501b-a23b-nvfp4", "k2-horizon-375b-a23b", "mistral-large-4-1t-a52b"]},
}


def load_scores(s3_user_prefix: str | None, local_dir: Path | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if local_dir is not None:
        for mid in ALL_PILOT_IDS:
            p = local_dir / f"{mid}.json"
            if p.exists():
                out[mid] = json.loads(p.read_text())
        return out
    assert s3_user_prefix, "Pass either --s3-user-prefix or --local-scores-dir"
    configure_coreweave_s3()
    for mid in ALL_PILOT_IDS:
        b = MODEL_BUCKET[mid]
        url = f"s3://{b}/marin/users/{s3_user_prefix}/agentic-macro-bpb/v6_pilot/scores/{mid}.json"
        sp = StoragePath(url)
        if sp.exists():
            out[mid] = json.loads(sp.read_text())
    return out


def extract_features(rec: dict[str, Any]) -> dict[str, float | None]:
    res = rec.get("results") or {}
    ch = res.get("chained") or {}
    b1 = res.get("b1") or {}
    b2 = res.get("b2") or {}
    gp = res.get("gpqa_hinted") or {}
    b1_h = b1.get("by_harness") or {}
    b2_s = b2.get("by_split") or {}
    return {
        "chain_all3_acc": ch.get("chain_all3_acc"),
        "chain_step_acc": ch.get("chain_step_acc"),
        "chain_mean_zbits": ch.get("chain_mean_zbits"),
        "chain_worst_zbits": ch.get("chain_worst_zbits"),
        "chain_min_margin_byte": ch.get("chain_min_margin_byte"),
        "b1_parse_rate": b1.get("b1_parse_rate"),
        "b1_exact_match": b1.get("b1_exact_match"),
        "b1_miniswe_em": (b1_h.get("mini-swe-agent") or {}).get("exact_match"),
        "b1_terminus2_em": (b1_h.get("terminus-2") or {}).get("exact_match"),
        "b1_opencode_em": (b1_h.get("opencode") or {}).get("exact_match"),
        "b2_overall_acc": b2.get("b2_overall_acc"),
        "b2_callable_acc": b2.get("b2_callable_acc"),
        "b2_irrelevance_acc": b2.get("b2_irrelevance_acc"),
        "b2_harness_call": (b2_s.get("harness_callable") or {}).get("exact_match"),
        "b2_harness_irrel": (b2_s.get("harness_irrelevance") or {}).get("exact_match"),
        "b2_bfcl_call": (b2_s.get("bfcl_callable") or {}).get("exact_match"),
        "b2_bfcl_irrel": (b2_s.get("bfcl_irrelevance") or {}).get("exact_match"),
        "gpqa_h0": gp.get("unhinted_h0"),
        "gpqa_mask_auc": gp.get("masking_auc"),
        "gpqa_trunc_auc": gp.get("truncation_auc"),
        "gpqa_mean_hint_auc": gp.get("mean_hint_auc"),
    }


def _zscore(vals: list[float]) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(np.std(arr))
    if sd < 1e-12:
        return [0.0 for _ in vals]
    mu = float(np.mean(arr))
    return [float((v - mu) / sd) for v in vals]


def evaluate_panel(
    model_ids: list[str],
    targets: dict[str, float],
    features_by_model: dict[str, dict[str, float | None]],
    predictor_specs: list[tuple[str, int]],
    *,
    baselines_by_model: dict[str, dict[str, float | None]] | None = None,
) -> dict[str, Any]:
    """Run pre-specified top-cluster evaluation (rho + 95% CI, pair_acc + CI, R^2) for every predictor."""
    panel: dict[str, Any] = {"n_models": len(model_ids), "models": model_ids, "predictors": {}}

    # Add optional z-scored composites when both chained and B1/B2 exist
    avail_m = [m for m in model_ids if m in features_by_model and m in targets]
    all_feats = {m: dict(features_by_model[m]) for m in avail_m}
    if baselines_by_model:
        for m in avail_m:
            for k, v in (baselines_by_model.get(m) or {}).items():
                all_feats[m][k] = v

    # Composite: mean(b1_exact_match, b2_overall_acc) and z(chain_all3_acc) + z(b1_b2_mean)
    for m in avail_m:
        b1v, b2v = all_feats[m].get("b1_exact_match"), all_feats[m].get("b2_overall_acc")
        if b1v is not None and b2v is not None:
            all_feats[m]["b1_b2_mean"] = 0.5 * (b1v + b2v)
    if all(all_feats[m].get("chain_mean_zbits") is not None and all_feats[m].get("b1_b2_mean") is not None for m in avail_m) and len(avail_m) >= 3:
        zc = _zscore([-float(all_feats[m]["chain_mean_zbits"]) for m in avail_m])  # lower zbits is better -> flip sign
        zb = _zscore([float(all_feats[m]["b1_b2_mean"]) for m in avail_m])
        for m, c_i, b_i in zip(avail_m, zc, zb):
            all_feats[m]["composite_chain_plus_iface"] = 0.5 * (c_i + b_i)

    for key, sign in predictor_specs:
        xs: list[float] = []
        ys: list[float] = []
        used: list[str] = []
        for m in avail_m:
            v = all_feats[m].get(key)
            if v is not None and not math.isnan(float(v)):
                xs.append(float(v))
                ys.append(float(targets[m]))
                used.append(m)
        if len(xs) >= 3:
            res = eval_predictor(xs, ys, sign=sign)
            res["values"] = {m: round(x, 5) for m, x in zip(used, xs)}
            panel["predictors"][key] = res
    return panel


def load_baselines() -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float | None]]]:
    """Load ground-truth agent_6/all_23 targets and prior benchmark/C10 baselines from sealed reports."""
    dec = json.loads((DATA_DIR / "december_scores.json").read_text())
    out = json.loads((DATA_DIR / "phase2_outside_models.json").read_text())
    p2 = json.loads((DATA_DIR / "phase2_step2_report.json").read_text())
    p3 = json.loads((DATA_DIR / "phase3_report.json").read_text())

    targets: dict[str, dict[str, float]] = {}
    baselines: dict[str, dict[str, float | None]] = {}

    for c in dec["checkpoints"]:
        cid = c["id"]
        sc = c.get("scores") or {}
        if "agent_6_mean" in sc:
            targets[cid] = {"agent_6_mean": float(sc["agent_6_mean"]), "all_23_mean": float(sc.get("all_23_mean", 0.0))}
            baselines[cid] = {
                "gpqa_official": sc.get("gpqa-diamond"),
                "supergpqa": sc.get("supergpqa-2500"),
                "lcb": sc.get("livecodebench"),
                "ifbench": sc.get("ifbench"),
            }
    for m in out["models"]:
        mid = m["id"]
        sc = m.get("december_scores") or {}
        if "agent_6_mean" in sc:
            targets[mid] = {"agent_6_mean": float(sc["agent_6_mean"]), "all_23_mean": float(sc.get("all_23_mean", 0.0))}
            baselines[mid] = {
                "gpqa_official": sc.get("gpqa-diamond"),
                "supergpqa": sc.get("supergpqa-2500"),
                "lcb": sc.get("livecodebench"),
                "ifbench": sc.get("ifbench"),
            }

    # Pull C10 from phase2_step2_report and C10_plain/Paloma from phase3_report
    for row in p2.get("models") or []:
        mid = row.get("model_id") or row.get("id")
        if mid in baselines:
            baselines[mid]["c10_prior"] = row.get("C10") or (row.get("variants") or {}).get("C10")
    for row in (p3.get("model_table") or p3.get("models") or []):
        if isinstance(row, dict):
            mid = row.get("model_id") or row.get("id")
            if mid in baselines:
                if row.get("c10_plain") is not None:
                    baselines[mid]["c10_plain_prior"] = row.get("c10_plain")
                if row.get("paloma_bpb") is not None:
                    baselines[mid]["paloma_bpb_prior"] = row.get("paloma_bpb")

    return targets, baselines


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze COORD-1930 pilot scores (#193).")
    parser.add_argument("--s3-user-prefix", default=None)
    parser.add_argument("--local-scores-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=DATA_DIR / "pilot_report.json")
    parser.add_argument("--s3-output", default=None, help="Optional S3 path to mirror report JSON")
    parser.add_argument("--print-json", action="store_true", help="Print full sealed JSON between markers for log capture")
    args = parser.parse_args()

    scores = load_scores(args.s3_user_prefix, args.local_scores_dir)
    missing = [m for m in ALL_PILOT_IDS if m not in scores]
    targets, baselines = load_baselines()
    feats = {m: extract_features(rec) for m, rec in scores.items()}

    # 1. Budget summary
    total_gpu_hr = 0.0
    by_gpu_type: dict[str, float] = {}
    per_model_timing: dict[str, dict[str, Any]] = {}
    for mid in ALL_PILOT_IDS:
        if mid not in scores:
            continue
        tm = scores[mid].get("timing") or {}
        gh = float(tm.get("gpu_hours") or 0.0)
        gt = str(tm.get("gpu_type") or "GPU")
        total_gpu_hr += gh
        by_gpu_type[gt] = round(by_gpu_type.get(gt, 0.0) + gh, 4)
        per_model_timing[mid] = {
            "gpu_type": gt,
            "total_gpus": tm.get("total_gpus"),
            "startup_seconds": tm.get("startup_seconds"),
            "total_seconds": tm.get("total_seconds"),
            "gpu_hours": round(gh, 4),
        }

    # 2. Part 1 — A1 Judge calibration
    a1_res = (scores.get("qwen3.8-27b") or {}).get("results", {}).get("a1_judge")

    # 3. Part 2 — Top-cluster panels (Dec frontier n=8, top-7 sensitivity, Mochi n=4, Combined n=12, Mochiko d512-d1536)
    part2_specs = [
        ("chain_all3_acc", +1),
        ("chain_step_acc", +1),
        ("chain_mean_zbits", -1),
        ("chain_worst_zbits", -1),
        ("chain_min_margin_byte", +1),
        ("b1_parse_rate", +1),
        ("b1_exact_match", +1),
        ("b1_miniswe_em", +1),
        ("b1_terminus2_em", +1),
        ("b1_opencode_em", +1),
        ("b2_overall_acc", +1),
        ("b2_callable_acc", +1),
        ("b2_irrelevance_acc", +1),
        ("b1_b2_mean", +1),
        ("composite_chain_plus_iface", +1),
        ("c10_prior", -1),
        ("c10_plain_prior", -1),
        ("supergpqa", +1),
        ("gpqa_official", +1),
        ("lcb", +1),
        ("ifbench", +1),
    ]
    agent6_t = {m: v["agent_6_mean"] for m, v in targets.items()}
    all23_t = {m: v["all_23_mean"] for m, v in targets.items()}

    dec_frontier_present = [m for m in DEC_FRONTIER_IDS if m in scores]
    dec_frontier_excl_inkling = [m for m in dec_frontier_present if m != "inkling-2-small"]
    dec_top7_present = [m for m in DEC_FRONTIER_IDS if m in scores and agent6_t.get(m, 0.0) >= 55.0]
    mochi_present = [m for m in MOCHI_IDS if m in scores]
    snowball_present = [m for m in SNOWBALL_IDS if m in scores]
    snowball_trained = [m for m in SNOWBALL_IDS if m in scores and m != "snowball-0921-sft"]

    # Mochiko SFT width-scaling ladder (target = model width d)
    mochiko_widths = {"mochiko-d512-sft": 512.0, "mochiko-d768-sft": 768.0, "mochiko-d1024-sft": 1024.0, "mochiko-d1536-sft": 1536.0}
    mochiko_present = [m for m in MOCHIKO_SFT_IDS if m in scores]
    mochiko_prior = {}
    if (DATA_DIR / "mochiko_report.json").exists():
        mrep = json.loads((DATA_DIR / "mochiko_report.json").read_text())
        for row in mrep.get("checkpoints") or []:
            cid = row.get("checkpoint_id")
            if cid in mochiko_widths:
                mochiko_prior[cid] = {
                    "paloma_bpb_prior": row.get("paloma_bpb"),
                    "c10_plain_prior": row.get("c10_plain_16k_zbits"),
                }

    # 4. Part 3 (F) — Hinted GPQA-Diamond on Snowball (n=5, trained n=4), Mochi (n=4), Pooled Marin (n=9)
    part3_specs = [
        ("gpqa_h0", +1),
        ("gpqa_mask_auc", +1),
        ("gpqa_trunc_auc", +1),
        ("gpqa_mean_hint_auc", +1),
        ("gpqa_official", +1),
        ("b1_exact_match", +1),
        ("b2_overall_acc", +1),
        ("b1_b2_mean", +1),
        ("supergpqa", +1),
        ("c10_prior", -1),
    ]

    # Exact Iris-measured GPU-hours for the 4 cancelled Mochi 16xGB200 runs (budget-cap stop at 01:19:14 UTC)
    cancelled_mochi_gb200_hr = {
        "mochi-sft-400407": round(1332.59 * 16 / 3600.0, 4),
        "mochi-sft2-404731": round(1323.18 * 16 / 3600.0, 4),
        "mochi-launch27-v2": round(821.53 * 16 / 3600.0, 4),
        "mochi-launch28-v2": round(829.20 * 16 / 3600.0, 4),
    }
    cancelled_total_hr = round(sum(cancelled_mochi_gb200_hr.values()), 4)
    grand_total_hr = round(total_gpu_hr + cancelled_total_hr, 4)

    # Exact ProxyStats completion tokens across 3,864 chat completions (3,564 Hinted GPQA-D + 300 B1/B2)
    snowball_proxy_completion_tokens = {
        "snowball-0921-sft": {"total_completion_tokens": 1535122, "mean_tokens_per_response": round(1535122 / 3864, 1)},
        "snowball-1005-sft": {"total_completion_tokens": 1738176, "mean_tokens_per_response": round(1738176 / 3864, 1)},
        "snowball-v0.1": {"total_completion_tokens": 1684349, "mean_tokens_per_response": round(1684349 / 3864, 1)},
        "snowball-arm-a": {"total_completion_tokens": 1999863, "mean_tokens_per_response": round(1999863 / 3864, 1)},
        "snowball-v0.2": {"total_completion_tokens": 2145673, "mean_tokens_per_response": round(2145673 / 3864, 1)},
    }

    report = {
        "n_scored": len(scores),
        "n_expected": len(ALL_PILOT_IDS),
        "missing_models": missing,
        "budget": {
            "completed_gpu_hours": round(total_gpu_hr, 4),
            "cancelled_partial_mochi_gb200_hours": cancelled_total_hr,
            "cancelled_partial_mochi_by_model": cancelled_mochi_gb200_hr,
            "total_gpu_hours": grand_total_hr,
            "cap_gpu_hours": 40.0,
            "within_cap": bool(grand_total_hr <= 40.0),
            "judge_api_usd": 0.0,
            "by_gpu_type_completed": by_gpu_type,
            "per_model_completed": per_model_timing,
        },
        "part1_a1_judge_calibration": a1_res,
        "part2_panels": {
            "dec_frontier_n8_agent6": evaluate_panel(dec_frontier_present, agent6_t, feats, part2_specs, baselines_by_model=baselines),
            "dec_frontier_n6_excl_inkling_agent6": evaluate_panel(dec_frontier_excl_inkling, agent6_t, feats, part2_specs, baselines_by_model=baselines),
            "dec_frontier_n8_all23": evaluate_panel(dec_frontier_present, all23_t, feats, part2_specs, baselines_by_model=baselines),
            "dec_frontier_top7_agent6": evaluate_panel(dec_top7_present, agent6_t, feats, part2_specs, baselines_by_model=baselines),
            "mochi_n4_agent6": evaluate_panel(mochi_present, agent6_t, feats, part2_specs + [("gpqa_mean_hint_auc", +1)], baselines_by_model=baselines),
            "mochi_plus_dec_n12_agent6": evaluate_panel(mochi_present + dec_frontier_present, agent6_t, feats, part2_specs, baselines_by_model=baselines),
            "mochiko_sft_n4_width": evaluate_panel(
                mochiko_present,
                mochiko_widths,
                feats,
                part2_specs[:15] + [("paloma_bpb_prior", -1), ("c10_plain_prior", -1)],
                baselines_by_model=mochiko_prior,
            ),
        },
        "part3_hinted_gpqa": {
            "snowball_all5_agent6": evaluate_panel(snowball_present, agent6_t, feats, part3_specs, baselines_by_model=baselines),
            "snowball_trained4_agent6": evaluate_panel(snowball_trained, agent6_t, feats, part3_specs, baselines_by_model=baselines),
            "mochi_n4_agent6": evaluate_panel(mochi_present, agent6_t, feats, part3_specs, baselines_by_model=baselines),
            "marin_pooled9_agent6": evaluate_panel(snowball_present + mochi_present, agent6_t, feats, part3_specs, baselines_by_model=baselines),
            "snowball_proxy_completion_tokens": snowball_proxy_completion_tokens,
            "curves_by_model": {
                m: (scores[m].get("results") or {}).get("gpqa_hinted")
                for m in snowball_present + mochi_present
                if (scores[m].get("results") or {}).get("gpqa_hinted")
            },
        },
        "per_model_scores": {
            m: {
                "agent_6_mean": agent6_t.get(m),
                "all_23_mean": all23_t.get(m),
                **feats[m],
            }
            for m in ALL_PILOT_IDS
            if m in scores
        },
    }

    text = json.dumps(report, indent=2) + "\n"
    if args.s3_output:
        configure_coreweave_s3()
        StoragePath(args.s3_output).write_text(text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text)

    # Concise stdout summary
    print(f"PILOT_SUMMARY: {len(scores)}/{len(ALL_PILOT_IDS)} scored | total={total_gpu_hr:.3f} GPU-hr (by_type={by_gpu_type})")
    if a1_res:
        print(
            f"  A1 Judge (qwen3.8-27b): FAR={a1_res['false_accept_rate']:.3f} (gate<=0.05: {a1_res['passes_far_le_5pct_gate']}) "
            f"| TAR={a1_res['true_accept_rate']:.3f} | parse_fails={a1_res['parse_fails']}"
        )
    for pname, pdict in [
        ("Dec frontier n=8 (agent6)", report["part2_panels"]["dec_frontier_n8_agent6"]),
        ("Dec frontier n=8 (all23)", report["part2_panels"]["dec_frontier_n8_all23"]),
        ("Mochi n=4 (agent6)", report["part2_panels"]["mochi_n4_agent6"]),
        ("Mochiko SFT n=4 (width)", report["part2_panels"]["mochiko_sft_n4_width"]),
        ("Snowball all5 (agent6)", report["part3_hinted_gpqa"]["snowball_all5_agent6"]),
        ("Snowball trained4 (agent6)", report["part3_hinted_gpqa"]["snowball_trained4_agent6"]),
        ("Mochi n=4 GPQA (agent6)", report["part3_hinted_gpqa"]["mochi_n4_agent6"]),
    ]:
        print(f"  [{pname}] (n={pdict['n_models']})")
        for k, v in pdict["predictors"].items():
            if k in ("chain_all3_acc", "chain_step_acc", "chain_mean_zbits", "chain_worst_zbits", "chain_min_margin_byte", "b1_exact_match", "b1_parse_rate", "b2_overall_acc", "b2_callable_acc", "b2_irrelevance_acc", "b1_b2_mean", "composite_chain_plus_iface", "gpqa_h0", "gpqa_mask_auc", "gpqa_trunc_auc", "gpqa_mean_hint_auc", "gpqa_official", "c10_prior", "c10_plain_prior", "supergpqa", "paloma_bpb_prior"):
                rho_s = f"{v['rho']:+.3f}" if v.get("rho") is not None else "   nan"
                pr_s = f"{v['pairs_right']:.3f}" if v.get("pairs_right") is not None else "  nan"
                r2_s = f"{v['r2']:.3f}" if v.get("r2") is not None else "  nan"
                print(f"    {k:28s}: rho={rho_s} CI={v['rho_ci95']} pair={pr_s} R2={r2_s}")
    print("PER_MODEL_TABLE:")
    for mid, row in report["per_model_scores"].items():
        print(f"  {mid:44s} ag6={str(row.get('agent_6_mean')):6s} ch3={str(row.get('chain_all3_acc')):7s} chZ={str(row.get('chain_mean_zbits')):8s} b1={str(row.get('b1_exact_match')):6s} b2={str(row.get('b2_overall_acc')):6s} gpqa0={str(row.get('gpqa_h0')):7s} maskAUC={str(row.get('gpqa_mask_auc')):7s} truncAUC={str(row.get('gpqa_trunc_auc')):7s}")
    if a1_res:
        print("A1_DETAIL:", json.dumps(a1_res))
    if args.print_json:
        print("PILOT_REPORT_JSON_BEGIN")
        print(json.dumps(report, separators=(",", ":")))
        print("PILOT_REPORT_JSON_END")


if __name__ == "__main__":
    main()
