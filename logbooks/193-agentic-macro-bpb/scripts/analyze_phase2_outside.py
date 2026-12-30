# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Phase 2 Step 2 statistical analysis: correlate finalist Variant C metrics across all
December-policy baselines, October-policy baselines, Snowball/Mochi checkpoints, and #155 teachers (#193).

Computes:
  - December cohort correlations vs December eval policy scores (TB2, SWE-multilingual, SWE-pro-hard,
    SWE-science, OT-TBLite, DS-1000, Agent-6, All-23) — both external baselines only and pooled with Snowball+Mochi
  - October cohort correlations vs October eval policy (#10197/#10283) scores (SWE-verified, TB2,
    OT-TBLite, DS-1000, BFCL, Agent-8, Core-4, All-23)
  - Pooled cross-policy correlations on overlapping benchmarks (TB2, OT-TBLite, DS-1000, GPQA-Diamond, IFBench, MRCR)
  - Within-family vs across-family rank correlations (model families with >=2 scored models)
  - #155 teachers without eval scores: finalist C scores alongside #155 Hublot agentic & chat pass rates
    (reporting Muse Spark Open separately as reference-policy self-score, excluded from correlations)
  - 10,000-resample model-bootstrap 95% CIs, item-bootstrap SNR, and cost per model.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from scipy.stats import kendalltau, pearsonr, rankdata, spearmanr

import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_phase2_variants import (
    ALL_6_DOMAINS,
    FIVE_REAL_DOMAINS,
    bootstrap_corr_ci,
    compute_model_norm_scale,
    evaluate_variant_on_doc,
    item_bootstrap_sd,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTSIDE_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase2_outside_models.json"
DEFAULT_DEC_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/december_scores.json"
DEFAULT_OUT_S3 = "s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/phase2_step2_report.json"

SCORE_ROOTS = (
    "s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/scores",
    "s3://marin-us-east-08a/marin/users/<user>/agentic-macro-bpb/v2/scores",
    "s3://marin-us-east-02a/marin/users/<user>/agentic-macro-bpb/v2/scores",
    "s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/scores_step2",
    "s3://marin-us-east-08a/marin/users/<user>/agentic-macro-bpb/v2/scores_step2",
    "s3://marin-us-east-02a/marin/users/<user>/agentic-macro-bpb/v2/scores_step2",
)


def infer_family(model_id: str, weights: str) -> str:
    low = (model_id + " " + weights).lower()
    if "snowball" in low:
        return "snowball"
    if "mochi" in low:
        return "mochi"
    if "qwen" in low:
        return "qwen"
    if "nemotron" in low:
        return "nemotron"
    if "gemma" in low:
        return "gemma"
    if "glm" in low:
        return "glm"
    if "k2-horizon" in low:
        return "k2"
    if "mistral" in low or "nemochonk" in low:
        return "mistral"
    if "deepseek" in low:
        return "deepseek"
    if "trinity" in low:
        return "trinity"
    if "kimi" in low:
        return "kimi"
    if "muse" in low:
        return "muse"
    if "inkling" in low:
        return "inkling"
    if "beam" in low:
        return "beam"
    if "granite" in low:
        return "granite"
    if "command" in low:
        return "cohere"
    if "ergo" in low:
        return "amazon"
    if "hy4" in low:
        return "tencent"
    if "kolibri" in low:
        return "aleph_alpha"
    if "ling" in low:
        return "inclusionai"
    if "gpt-oss" in low:
        return "openai"
    return "other"


def load_score_doc(model_id: str) -> dict[str, Any] | None:
    for root in SCORE_ROOTS:
        sp = StoragePath(prefix_join(root, f"{model_id}.json"))
        if sp.exists():
            return json.loads(sp.read_text())
    return None


def corr_panel(
    rows: list[dict[str, Any]],
    metric_keys: list[tuple[str, int]],
    targets: tuple[str, ...],
    score_getter,
    *,
    min_n: int = 4,
) -> dict[str, Any]:
    out: dict[str, Any] = {"n_models": len(rows), "models": [r["id"] for r in rows], "targets": {}}
    for tgt in targets:
        sub = [r for r in rows if score_getter(r, tgt) is not None]
        if len(sub) < min_n:
            continue
        y = np.array([score_getter(r, tgt) for r in sub], dtype=np.float64)
        t_res = {}
        for mkey, sign in metric_keys:
            xs = [r["metrics"].get(mkey) for r in sub]
            if any(v is None or math.isnan(v) for v in xs):
                continue
            x = np.array(xs, dtype=np.float64)
            rho, lo, hi = bootstrap_corr_ci(x, y, sign)
            t_res[mkey] = {
                "n": len(sub),
                "sign": sign,
                "spearman": round(rho, 4),
                "ci95": [round(lo, 4) if not math.isnan(lo) else None, round(hi, 4) if not math.isnan(hi) else None],
                "pearson": round(float(pearsonr(sign * x, y)[0]), 4) if np.std(x) > 0 else None,
                "kendall": round(float(kendalltau(sign * x, y)[0]), 4) if np.std(x) > 0 else None,
            }
        out["targets"][tgt] = t_res
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase 2 Step 2 outside models + Step 1 checkpoints (#193).")
    parser.add_argument("--outside-json", default=str(DEFAULT_OUTSIDE_JSON))
    parser.add_argument("--december-json", default=str(DEFAULT_DEC_JSON))
    parser.add_argument("--finalists-json", required=True, help="JSON list of finalist variant specs")
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    args = parser.parse_args()

    configure_coreweave_s3()
    outside = json.loads(Path(args.outside_json).read_text())
    dec = json.loads(Path(args.december_json).read_text())
    finalists = json.loads(Path(args.finalists_json).read_text())

    # Assemble all model entries (Step 1 checkpoints + Step 2 outside models).
    entries: list[dict[str, Any]] = []
    for c in dec["checkpoints"]:
        entries.append(
            {
                "id": c["id"],
                "cohorts": ["marin_step1", *(["december_full23"] if c.get("complete_23") else ["snowball_merge"])],
                "family": c["family"],
                "weights": c["weights"],
                "revision": c.get("revision"),
                "is_reference_policy": False,
                "december_scores": c["scores"],
                "october_scores": outside["snowball_v01_october_scores"] if c["id"] == "snowball-v0.1" else None,
                "hublot_155": None,
            }
        )
    for m in outside["models"]:
        entries.append(
            {
                "id": m["id"],
                "cohorts": m["cohorts"],
                "family": infer_family(m["id"], m["weights"]),
                "weights": m["weights"],
                "revision": m.get("revision"),
                "is_reference_policy": bool(m.get("is_reference_policy", False)),
                "december_scores": m.get("december_scores"),
                "october_scores": m.get("october_scores"),
                "hublot_155": m.get("hublot_155"),
            }
        )

    scored_rows: list[dict[str, Any]] = []
    missing_ids: list[str] = []
    for e in entries:
        doc = load_score_doc(e["id"])
        if doc is None:
            missing_ids.append(e["id"])
            continue
        metrics: dict[str, float] = {}
        metrics_by_domain: dict[str, dict[str, float]] = {}
        item_sds: dict[str, float] = {}
        for fspec in finalists:
            fid = fspec["id"]
            doms = tuple(fspec["domains"])
            tthird = tuple(fspec["turn_third"]) if fspec.get("turn_third") else None
            mt = compute_model_norm_scale(doc, doms, None)
            val, by_dom = evaluate_variant_on_doc(
                doc,
                domains=doms,
                pool_recipe=fspec["pool_recipe"],
                k=int(fspec["k"]),
                metric=fspec["metric"],
                split=None,
                decisive_only=bool(fspec.get("decisive_only", True)),
                turn_third=tthird,
                use_trunc=bool(fspec.get("use_trunc", False)),
                model_temp=mt,
            )
            metrics[fid] = round(val, 5)
            metrics_by_domain[fid] = {d: round(float(np.mean(vs)), 5) for d, vs in by_dom.items() if vs}
            item_sds[fid] = round(item_bootstrap_sd(by_dom), 5)
            # Also report held-out half alone for direct comparison with Step 1!
            val_ho, _ = evaluate_variant_on_doc(
                doc,
                domains=doms,
                pool_recipe=fspec["pool_recipe"],
                k=int(fspec["k"]),
                metric=fspec["metric"],
                split="held_out",
                decisive_only=bool(fspec.get("decisive_only", True)),
                turn_third=tthird,
                use_trunc=bool(fspec.get("use_trunc", False)),
                model_temp=compute_model_norm_scale(doc, doms, "held_out"),
            )
            metrics[f"{fid}__held_out"] = round(val_ho, 5)

        scored_rows.append(
            {
                **e,
                "n_scored_questions": doc["n_scored"],
                "n_failed_questions": doc["n_failed"],
                "used_chat_template": doc.get("used_chat_template"),
                "timing": doc["timing"],
                "metrics": metrics,
                "metrics_by_domain": metrics_by_domain,
                "item_sds": item_sds,
            }
        )

    mkeys = [(f["id"], int(f["sign"])) for f in finalists] + [(f"{f['id']}__held_out", int(f["sign"])) for f in finalists]

    # Exclude reference policy (Muse Spark Open) from all correlation cohorts!
    non_ref = [r for r in scored_rows if not r["is_reference_policy"]]

    # 1. December baselines (external only, and external + Marin full-23)
    dec_ext = [r for r in non_ref if r["december_scores"] is not None and "marin_step1" not in r["cohorts"]]
    dec_all = [r for r in non_ref if r["december_scores"] is not None and ("december_full23" in r["cohorts"] or "marin_step1" not in r["cohorts"])]
    dec_targets = ("agent_6_mean", "tb2", "swebench-multilingual", "swebench-pro-hard", "swebench-science", "ot-tblite", "ds-1000", "all_23_mean")

    # 2. October baselines (13 external only, and 13 external + snowball-v0.1 = 14)
    oct_ext = [r for r in non_ref if r["october_scores"] is not None and "marin_step1" not in r["cohorts"]]
    oct_all = [r for r in non_ref if r["october_scores"] is not None]
    oct_targets = ("oct_agent_8_mean", "oct_core_4_mean", "swebench-verified", "tb2-recovery", "ot-tblite-recovery", "ds-1000-local", "bfclparity-pi", "oct_all_23_mean")

    # 3. Pooled cross-policy overlapping benchmarks (deduped by model id; use Dec score when a model has both like snowball-v0.1)
    overlap_map = {
        "tb2_overlap": ("tb2", "tb2-recovery"),
        "ot_tblite_overlap": ("ot-tblite", "ot-tblite-recovery"),
        "ds1000_overlap": ("ds-1000", "ds-1000-local"),
        "gpqa_overlap": ("gpqa-diamond", "gpqa-diamond"),
        "ifbench_overlap": ("ifbench", "ifbench"),
        "mrcr_overlap": ("mrcr", "mrcr"),
    }

    def _get_overlap(row: dict[str, Any], key: str) -> float | None:
        dk, ok = overlap_map[key]
        if row["december_scores"] and row["december_scores"].get(dk) is not None:
            return float(row["december_scores"][dk])
        if row["october_scores"] and row["october_scores"].get(ok) is not None:
            return float(row["october_scores"][ok])
        return None

    pooled_eval_rows = [r for r in non_ref if (r["december_scores"] is not None and "snowball_merge" not in r["cohorts"]) or r["october_scores"] is not None]
    pooled_ext_rows = [r for r in pooled_eval_rows if "marin_step1" not in r["cohorts"]]

    # 4. #155 Hublot teachers correlation against #155 agentic & chat pass rates (excluding Muse Spark ref policy!)
    hublot_nonref = [r for r in non_ref if r["hublot_155"] and r["hublot_155"].get("agentic")]

    def _get_hublot(row: dict[str, Any], key: str) -> float | None:
        h = row.get("hublot_155") or {}
        if key == "hublot_agentic_micro":
            return h.get("agentic", {}).get("micro_pass_rate")
        if key == "hublot_agentic_macro":
            return h.get("agentic", {}).get("macro_source_pass_rate")
        if key == "hublot_chat_macro":
            return h.get("chat", {}).get("macro_source_pass_rate")
        return None

    # 5. Within-family correlations (for families with >= 3 scored models on a shared eval target)
    #    and across-family correlations (1 family-mean row per model family).
    by_fam = collections.defaultdict(list)
    for r in pooled_eval_rows:
        by_fam[r["family"]].append(r)
    within_family = {}
    family_mean_rows = []
    for fam, grp in sorted(by_fam.items()):
        if len(grp) >= 3:
            within_family[fam] = corr_panel(
                grp, mkeys, ("tb2_overlap", "ot_tblite_overlap", "ds1000_overlap"), _get_overlap, min_n=3
            )
        # Aggregate family mean for across-family correlation
        fam_metrics = {
            mk: float(np.mean([r["metrics"][mk] for r in grp if mk in r["metrics"]]))
            for mk, _ in mkeys
            if any(mk in r["metrics"] for r in grp)
        }
        fam_overlap = {}
        for ok in overlap_map:
            vals = [v for r in grp if (v := _get_overlap(r, ok)) is not None]
            if vals:
                fam_overlap[ok] = float(np.mean(vals))
        family_mean_rows.append({"id": fam, "metrics": fam_metrics, "overlap": fam_overlap})

    panels = {
        "december_external_only": corr_panel(dec_ext, mkeys, dec_targets, lambda r, t: r["december_scores"].get(t)),
        "december_all_with_marin": corr_panel(dec_all, mkeys, dec_targets, lambda r, t: r["december_scores"].get(t)),
        "october_external_only": corr_panel(oct_ext, mkeys, oct_targets, lambda r, t: r["october_scores"].get(t)),
        "october_all": corr_panel(oct_all, mkeys, oct_targets, lambda r, t: r["october_scores"].get(t)),
        "pooled_external_only": corr_panel(pooled_ext_rows, mkeys, tuple(overlap_map.keys()), _get_overlap),
        "pooled_overlap": corr_panel(pooled_eval_rows, mkeys, tuple(overlap_map.keys()), _get_overlap),
        "across_family_overlap": corr_panel(
            family_mean_rows, mkeys, tuple(overlap_map.keys()), lambda r, t: r["overlap"].get(t)
        ),
        "hublot_155_nonref": corr_panel(hublot_nonref, mkeys, ("hublot_agentic_micro", "hublot_agentic_macro", "hublot_chat_macro"), _get_hublot),
        "within_family_overlap": within_family,
    }

    report = {
        "finalists": finalists,
        "n_scored_total": len(scored_rows),
        "missing_models": missing_ids,
        "panels": panels,
        "models": scored_rows,
    }
    StoragePath(args.out_s3).write_text(json.dumps(report, indent=2))
    print("=== PHASE 2 STEP 2 REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
