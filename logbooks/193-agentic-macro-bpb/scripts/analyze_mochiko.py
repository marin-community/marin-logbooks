# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Synthesize Mochiko 4x5 scoring results (Paloma, Uncheatable, C10_plain, C10_chat)
with existing downstream evals (logbooks#67 OlympiadBench, Next-Action F1, AgenticBPB)
and Phase 3 Mochi anchors (marin-mochi-base, mochi-sft-400407).

Runs in-region on CPU (reads v5_mochiko/scores/*.json from S3 and writes sealed JSON).
"""

from __future__ import annotations

import argparse
import base64
import gzip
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
from analyze_topcluster import eval_predictor
from score_mochiko import MOCHIKO_CHECKPOINTS

REPO_ROOT = Path(__file__).resolve().parents[3]
P3_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase3_report.json"
P2_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase2_step2_report.json"

RUNG_ORDER = ["d512", "d768", "d1024", "d1536", "d6144"]
RUNG_WIDTH = {"d512": 512, "d768": 768, "d1024": 1024, "d1536": 1536, "d6144": 6144}
STAGE_ORDER = ["ctx4k", "ctx16k", "ctx65k", "ctx262k", "sft"]

# Verified existing downstream scores from logbooks#67 & S3 OlympiadBench CSVs (amb193-mochiko-inventory-v3)
# and marin#9126 (4K Levanter Paloma reference).
EXISTING_DOWNSTREAM: dict[tuple[str, str], dict[str, float | None]] = {
    # 4K base (Mix25 4K = Mochiko ctx4k exact checkpoints)
    ("d512", "ctx4k"): {"olymp_h0": 0.00625, "olymp_mask_auc": 0.06491, "olymp_mask_h1": 0.16803, "olymp_trunc_auc": 0.00853, "olymp_trunc_h1": 0.03597, "agentic_bpb_65k": 0.3736, "agentic_bpb_4k": 0.4178, "paloma_levanter_9126": None},
    ("d768", "ctx4k"): {"olymp_h0": 0.01155, "olymp_mask_auc": 0.10950, "olymp_mask_h1": 0.31069, "olymp_trunc_auc": 0.01753, "olymp_trunc_h1": 0.08273, "agentic_bpb_65k": 0.3056, "agentic_bpb_4k": 0.3352, "paloma_levanter_9126": 1.07933},
    ("d1024", "ctx4k"): {"olymp_h0": 0.01651, "olymp_mask_auc": 0.12756, "olymp_mask_h1": 0.39122, "olymp_trunc_auc": 0.03514, "olymp_trunc_h1": 0.11355, "agentic_bpb_65k": 0.2455, "agentic_bpb_4k": 0.2682, "paloma_levanter_9126": 0.995244},
    ("d1536", "ctx4k"): {"olymp_h0": 0.03521, "olymp_mask_auc": 0.26357, "olymp_mask_h1": 0.60525, "olymp_trunc_auc": 0.10548, "olymp_trunc_h1": 0.30687, "agentic_bpb_65k": 0.2398, "agentic_bpb_4k": 0.2193, "paloma_levanter_9126": 0.918442},
    # 65K LCE (Mix25 65K LCE = Mochiko ctx65k)
    ("d512", "ctx65k"): {"olymp_h0": 0.00635, "olymp_mask_auc": 0.06013, "olymp_mask_h1": 0.14542, "olymp_trunc_auc": 0.00927, "olymp_trunc_h1": 0.04008, "agentic_bpb_65k": 0.3042, "agentic_bpb_4k": 0.4072},
    ("d768", "ctx65k"): {"olymp_h0": 0.01064, "olymp_mask_auc": 0.10665, "olymp_mask_h1": 0.31632, "olymp_trunc_auc": 0.01669, "olymp_trunc_h1": 0.07910, "agentic_bpb_65k": 0.2429, "agentic_bpb_4k": 0.3269},
    ("d1024", "ctx65k"): {"olymp_h0": 0.01665, "olymp_mask_auc": 0.14240, "olymp_mask_h1": 0.42090, "olymp_trunc_auc": 0.03938, "olymp_trunc_h1": 0.12414, "agentic_bpb_65k": 0.1851, "agentic_bpb_4k": 0.2607},
    ("d1536", "ctx65k"): {"olymp_h0": 0.04241, "olymp_mask_auc": 0.27851, "olymp_mask_h1": 0.67137, "olymp_trunc_auc": 0.12150, "olymp_trunc_h1": 0.35754, "agentic_bpb_65k": 0.1491, "agentic_bpb_4k": 0.2126},
    # 262K-then-SFT (Mochiko SFT; next_action_f1 & agentic_bpb from 65K-SFT twin in logbooks#67 noted explicitly)
    ("d512", "sft"): {"olymp_h0": 0.00506, "olymp_mask_auc": 0.06226, "olymp_mask_h1": 0.16966, "olymp_trunc_auc": 0.00667, "olymp_trunc_h1": 0.02662, "olymp_chat_h0_65k_twin": 0.00859, "next_action_f1_65k_twin": 0.228, "next_action_em_65k_twin": 0.001, "agentic_bpb_65k_twin": 0.2759, "agentic_bpb_4k_twin": 0.3747},
    ("d768", "sft"): {"olymp_h0": 0.00911, "olymp_mask_auc": 0.08699, "olymp_mask_h1": 0.24809, "olymp_trunc_auc": 0.01178, "olymp_trunc_h1": 0.04542, "olymp_chat_h0_65k_twin": 0.01202, "next_action_f1_65k_twin": 0.263, "next_action_em_65k_twin": 0.006, "agentic_bpb_65k_twin": 0.2116, "agentic_bpb_4k_twin": 0.2929},
    ("d1024", "sft"): {"olymp_h0": 0.01446, "olymp_mask_auc": 0.12607, "olymp_mask_h1": 0.41279, "olymp_trunc_auc": 0.03372, "olymp_trunc_h1": 0.13731, "olymp_chat_h0_65k_twin": 0.02161, "next_action_f1_65k_twin": 0.282, "next_action_em_65k_twin": 0.007, "agentic_bpb_65k_twin": 0.1585, "agentic_bpb_4k_twin": 0.2315},
    ("d1536", "sft"): {"olymp_h0": 0.04628, "olymp_mask_auc": 0.28111, "olymp_mask_h1": 0.69885, "olymp_trunc_auc": 0.10685, "olymp_trunc_h1": 0.26164, "olymp_chat_h0_65k_twin": 0.12968, "next_action_f1_65k_twin": 0.309, "next_action_em_65k_twin": 0.010, "agentic_bpb_65k_twin": 0.1239, "agentic_bpb_4k_twin": 0.1846},
    # Mochi d6144 anchors
    ("d6144", "ctx262k"): {"olymp_h0": 0.37829, "agentic_bpb_65k": 0.0809},
    ("d6144", "sft"): {"olymp_h0": 0.41867, "olymp_chat_h0_65k_twin": 0.60692, "next_action_f1_65k_twin": 0.418, "next_action_em_65k_twin": 0.031, "agentic_bpb_65k_twin": 0.0660},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Mochiko 4x5 ladder scores against downstream evals (#193).")
    parser.add_argument("--scores-root", required=True, help="S3 dir containing mochiko-*.json files")
    parser.add_argument("--out-s3", default=None)
    parser.add_argument("--emit-b64-gz", action="store_true")
    args = parser.parse_args()

    configure_coreweave_s3()
    p3 = json.loads(P3_JSON.read_text())
    p2 = json.loads(P2_JSON.read_text())
    p2_by_id = {m["id"]: m for m in p2["models"]}

    records: list[dict[str, Any]] = []
    missing: list[str] = []
    total_gpu_hours = 0.0

    for ckpt_id, meta in sorted(MOCHIKO_CHECKPOINTS.items()):
        p = StoragePath(prefix_join(args.scores_root, f"{ckpt_id}.json"))
        if not p.exists():
            missing.append(ckpt_id)
            continue
        d = json.loads(p.read_text())
        gh = float((d.get("timing") or {}).get("gpu_hours") or 0.0)
        total_gpu_hours += gh
        ds = EXISTING_DOWNSTREAM.get((meta["size"], meta["stage"]), {})
        rec = {
            "id": ckpt_id,
            "size": meta["size"],
            "width": RUNG_WIDTH[meta["size"]],
            "stage": meta["stage"],
            "stage_idx": STAGE_ORDER.index(meta["stage"]),
            "step": meta["step"],
            "paloma_macro_bpb": d["paloma"]["macro_bpb"],
            "uncheatable_macro_bpb": d["uncheatable"]["macro_bpb"],
            "c10_plain_4k": d["c10_plain_4k"]["summary"]["full"]["c10_plain_zbits"],
            "c10_plain_4k_acc": d["c10_plain_4k"]["summary"]["full"]["c10_plain_acc_norm"],
            "c10_plain_16k": d["c10_plain_16k"]["summary"]["full"]["c10_plain_zbits"] if d.get("c10_plain_16k") else None,
            "c10_plain_16k_acc": d["c10_plain_16k"]["summary"]["full"]["c10_plain_acc_norm"] if d.get("c10_plain_16k") else None,
            "c10_chat_16k": d["c10_chat_16k"]["summary"]["full"]["c10_plain_zbits"] if d.get("c10_chat_16k") else None,
            "c10_chat_16k_acc": d["c10_chat_16k"]["summary"]["full"]["c10_plain_acc_norm"] if d.get("c10_chat_16k") else None,
            "gpu_hours": round(gh, 4),
            "downstream": ds,
        }
        records.append(rec)

    # Append Mochi d6144 anchors from Phase 3 & Phase 2
    mb = p3["models"]["marin-mochi-base"]
    ms = p3["models"]["mochi-sft-400407"]
    ms2 = p2_by_id["mochi-sft-400407"]
    records.append({
        "id": "marin-mochi-base",
        "size": "d6144",
        "width": 6144,
        "stage": "ctx262k",
        "stage_idx": 3,
        "step": 393491,
        "paloma_macro_bpb": mb["paloma_macro_bpb"],
        "uncheatable_macro_bpb": mb["uncheatable_macro_bpb"],
        "c10_plain_4k": None,
        "c10_plain_16k": mb["c10_plain_full"],
        "c10_plain_16k_acc": mb.get("c10_plain_acc_full"),
        "c10_chat_16k": None,
        "gpu_hours": 0.0,
        "downstream": EXISTING_DOWNSTREAM[("d6144", "ctx262k")],
    })
    records.append({
        "id": "mochi-sft-400407",
        "size": "d6144",
        "width": 6144,
        "stage": "sft",
        "stage_idx": 4,
        "step": 400407,
        "paloma_macro_bpb": ms["paloma_macro_bpb"],
        "uncheatable_macro_bpb": ms["uncheatable_macro_bpb"],
        "c10_plain_4k": None,
        "c10_plain_16k": ms["c10_plain_full"],
        "c10_plain_16k_acc": ms.get("c10_plain_acc_full"),
        "c10_chat_16k": ms2["metrics"]["C10_midlate_k6_hard_zbits"],
        "gpu_hours": 0.0,
        "downstream": EXISTING_DOWNSTREAM[("d6144", "sft")],
    })

    # Helper to compute correlations on any subset of records
    def corr_suite(sub: list[dict[str, Any]], target_fn, target_sign: int = +1) -> dict[str, Any]:
        out: dict[str, Any] = {"n_total": len(sub), "metrics": {}}
        for mkey, msgn in [
            ("paloma_macro_bpb", -1),
            ("uncheatable_macro_bpb", -1),
            ("c10_plain_4k", -1),
            ("c10_plain_16k", -1),
            ("c10_chat_16k", -1),
            ("c10_plain_16k_acc", +1),
        ]:
            pts = []
            for r in sub:
                xv = r.get(mkey)
                yv = target_fn(r)
                if xv is not None and yv is not None:
                    pts.append((xv, target_sign * yv))
            if len(pts) >= 3:
                xs, ys = zip(*pts)
                out["metrics"][mkey] = eval_predictor(list(xs), list(ys), sign=msgn)
        return out

    mochiko_only = [r for r in records if r["size"] != "d6144"]

    # 1. Across-rung ordering within each stage (Mochiko 4 rungs, and 5 rungs incl. Mochi where available)
    by_stage: dict[str, Any] = {}
    for st in STAGE_ORDER:
        sub4 = sorted([r for r in mochiko_only if r["stage"] == st], key=lambda r: r["width"])
        sub5 = sorted([r for r in records if r["stage"] == st], key=lambda r: r["width"])
        by_stage[st] = {
            "rungs_4_vs_width": corr_suite(sub4, lambda r: float(r["width"])),
            "rungs_5_vs_width": corr_suite(sub5, lambda r: float(r["width"])) if len(sub5) > len(sub4) else None,
            "rungs_4_vs_olymp_mask_auc": corr_suite(sub4, lambda r: r["downstream"].get("olymp_mask_auc")),
            "rungs_4_vs_olymp_trunc_auc": corr_suite(sub4, lambda r: r["downstream"].get("olymp_trunc_auc")),
            "rungs_4_vs_next_action_f1": corr_suite(sub4, lambda r: r["downstream"].get("next_action_f1_65k_twin")),
            "rungs_5_vs_next_action_f1": corr_suite(sub5, lambda r: r["downstream"].get("next_action_f1_65k_twin")),
            "rungs_4_vs_agentic_bpb_65k": corr_suite(
                sub4,
                lambda r: r["downstream"].get("agentic_bpb_65k") or r["downstream"].get("agentic_bpb_65k_twin"),
                target_sign=-1,
            ),
            "rungs_5_vs_agentic_bpb_65k": corr_suite(
                sub5,
                lambda r: r["downstream"].get("agentic_bpb_65k") or r["downstream"].get("agentic_bpb_65k_twin"),
                target_sign=-1,
            ),
        }

    # 2. Within-rung stage transitions (ctx4k -> ctx16k -> ctx65k -> ctx262k -> sft)
    by_rung: dict[str, Any] = {}
    for sz in RUNG_ORDER:
        sub = sorted([r for r in records if r["size"] == sz], key=lambda r: r["stage_idx"])
        # Compute stage-to-stage deltas (negative = improved for BPB/zbits)
        by_st = {r["stage"]: r for r in sub}
        deltas: dict[str, Any] = {}
        for s_prev, s_next in [("ctx4k", "ctx16k"), ("ctx16k", "ctx65k"), ("ctx65k", "ctx262k"), ("ctx4k", "ctx262k"), ("ctx262k", "sft"), ("ctx65k", "sft")]:
            if s_prev in by_st and s_next in by_st:
                a, b = by_st[s_prev], by_st[s_next]
                drow = {}
                for mk in ("paloma_macro_bpb", "uncheatable_macro_bpb", "c10_plain_4k", "c10_plain_16k"):
                    if a.get(mk) is not None and b.get(mk) is not None:
                        drow[mk] = round(b[mk] - a[mk], 5)
                deltas[f"{s_prev}_to_{s_next}"] = drow
        by_rung[sz] = {
            "n_stages": len(sub),
            "vs_stage_order": corr_suite(sub, lambda r: float(r["stage_idx"])),
            "deltas": deltas,
        }

    # 3. Pooled rung x stage correlations (12 Mochiko cells with OlympiadBench / AgenticBPB, and 14 incl. Mochi)
    pooled_12 = [r for r in mochiko_only if r["stage"] in ("ctx4k", "ctx65k", "sft")]
    pooled_14 = [r for r in records if r["downstream"].get("agentic_bpb_65k") is not None or r["downstream"].get("agentic_bpb_65k_twin") is not None]
    pooled_lce_sft_8 = [r for r in mochiko_only if r["stage"] in ("ctx65k", "sft")]
    pooled_262_sft_10 = [r for r in records if r["stage"] in ("ctx262k", "sft")]

    pooled = {
        "mochiko_12_vs_olymp_mask_auc": corr_suite(pooled_12, lambda r: r["downstream"].get("olymp_mask_auc")),
        "mochiko_12_vs_olymp_trunc_auc": corr_suite(pooled_12, lambda r: r["downstream"].get("olymp_trunc_auc")),
        "mochiko_12_vs_agentic_bpb_65k": corr_suite(
            pooled_12,
            lambda r: r["downstream"].get("agentic_bpb_65k") or r["downstream"].get("agentic_bpb_65k_twin"),
            target_sign=-1,
        ),
        "mochiko_12_vs_agentic_bpb_4k": corr_suite(
            pooled_12,
            lambda r: r["downstream"].get("agentic_bpb_4k") or r["downstream"].get("agentic_bpb_4k_twin"),
            target_sign=-1,
        ),
        "mochiko_plus_mochi_14_vs_agentic_bpb_65k": corr_suite(
            pooled_14,
            lambda r: r["downstream"].get("agentic_bpb_65k") or r["downstream"].get("agentic_bpb_65k_twin"),
            target_sign=-1,
        ),
        "mochiko_lce65k_and_sft_8_vs_agentic_bpb_65k": corr_suite(
            pooled_lce_sft_8,
            lambda r: r["downstream"].get("agentic_bpb_65k") or r["downstream"].get("agentic_bpb_65k_twin"),
            target_sign=-1,
        ),
        "mochiko_lce65k_and_sft_8_vs_olymp_mask_auc": corr_suite(
            pooled_lce_sft_8,
            lambda r: r["downstream"].get("olymp_mask_auc"),
        ),
        "mochiko_plus_mochi_262k_sft_10_vs_stage": corr_suite(
            pooled_262_sft_10, lambda r: float(r["stage_idx"])
        ),
    }

    report = {
        "version": "mochiko_v1",
        "directive": "COORD-1835-USER-mochiko",
        "n_mochiko_scored": len(mochiko_only),
        "missing": missing,
        "total_mochiko_h100_hours": round(total_gpu_hours, 3),
        "records": records,
        "by_stage": by_stage,
        "by_rung": by_rung,
        "pooled": pooled,
    }
    raw = json.dumps(report, indent=2) + "\n"
    if args.out_s3:
        StoragePath(args.out_s3).write_text(raw)
    if args.emit_b64_gz:
        b64 = base64.b64encode(gzip.compress(raw.encode("utf-8"))).decode("ascii")
        print("<<<MOCHIKO_REPORT_GZ_B64_START>>>")
        for i in range(0, len(b64), 120):
            print(b64[i : i + 120])
        print("<<<MOCHIKO_REPORT_GZ_B64_END>>>")
    else:
        print(raw[:4000])


if __name__ == "__main__":
    main()
