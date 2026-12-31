#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Fast zero-GPU read-only paired-scoring audit on cw-us-east-02a for the 4-stage ladder + RL200 sidecar.

Computes exact item-for-item paired W/L, McNemar p, and 95% cluster-bootstrap CIs on existing
sealed S3 evals (launches NO evals, reads ZERO trace blobs):
  - Step 1: SFT1 (400407, BF16 std) -> SFT2 (404731, BF16 std) [training change only, same protocol]
  - Step 2: SFT2 (404731, BF16 std) -> SFT2 @ 7200+MXFP8 [protocol change only]
  - Sidecar A: SFT1 (BF16 std) -> RL200 (BF16 std)
  - Sidecar B: SFT2 (BF16 std) -> RL200 (BF16 std)
  - Control: SFT2 @ 7200+MXFP8 -> SFT2 Arm D @ 7200+MXFP8+DSpark+sticky

Also extracts raw record.json protocol metadata for every (model, family) cell so the report can
state plainly which cells match protocols and which are missing or mismatched.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.rollout_results import SCORED_OUTCOMES, benchmark_scores, terminal_attempts
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_arms import _mcnemar_exact_p, _paired_cluster_bootstrap

EVALS_ROOT_02A = "s3://marin-us-east-02a/marin/evals"
BASELINES_GZ = "s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/sft2_dec2026_baselines_compact.json.gz"
ARMD_GZ = "s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/armd_mxfp8_tool7200_compact.json.gz"
OUT_S3 = "s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/ladder_steps_paired_02a.json"

CHAT_17 = [
    "gpqa-diamond",
    "arc-agi-2",
    "simpleqa-verified",
    "facts-grounding-v2",
    "imo-answerbench",
    "imo-proofbench",
    "genomeqa",
    "physics-verified",
    "pdbthink",
    "frontierscience-olympiad",
    "frontierscience-research",
    "ifbench",
    "livecodebench",
    "mrcr",
    "longbench-v2",
    "multichallenge",
    "supergpqa-2500",
]
AGENT_6 = [
    "tb2",
    "ds-1000",
    "ot-tblite",
    "swebench-multilingual",
    "swebench-pro-hard",
    "swebench-science",
]
ALL_23 = CHAT_17 + AGENT_6

SLUGS = {
    "sft1": "mochi-sft-step400407",
    "rl200": "mochi-sft-step400407-big-mochi-rl-step200",
    "sft2_bf16": "mochi-sft2-step404731",
    "sft2_mxfp8": "mochi-sft2-step404731-mxfp8",
    "armd": "mochi-sft2-step404731-loopfix-armd-mxfp8",
}


def _read_raw_record(run_dir: str) -> dict[str, Any]:
    rec_url = f"{run_dir.rstrip('/')}/record.json"
    try:
        fs, path = fs_factory.url_to_fs(rec_url)
        if not fs.exists(path):
            return {"status": "missing"}
        with fs.open(path, "rb") as f:
            raw = json.loads(f.read().decode("utf-8"))
        cfg = raw.get("config") or {}
        proto = raw.get("protocol") or {}
        env = raw.get("environment") or {}
        return {
            "status": str(raw.get("status", "unknown")),
            "results_path": raw.get("results_path"),
            "agent_timeout_clock": cfg.get("agent_timeout_clock") or proto.get("agent_timeout_clock") or ("tool" if "tool7200" in run_dir else "standard"),
            "policy_version": raw.get("policy_version") or proto.get("policy_version") or "",
            "primary_metric": proto.get("primary_metric") or "",
            "judge_model": cfg.get("judge_model") or proto.get("judge_model") or env.get("judge_model") or "",
        }
    except Exception as exc:
        return {"status": f"err:{type(exc).__name__}"}


def _scan_lightweight(run_dir: str) -> dict[str, Any]:
    """Read ONLY terminal_attempts + benchmark_scores(include_trials=True) — zero blob reads."""
    meta = _read_raw_record(run_dir)
    results_path = meta.get("results_path") or f"{run_dir.rstrip('/')}/results"
    reader = ReadView(results_path)
    attempts = terminal_attempts(reader)
    scores_map = benchmark_scores(reader, include_trials=True)
    _, bench_score = max(scores_map.items(), key=lambda kv: kv[1].coverage.n_scored)
    primary_metric = str(bench_score.protocol.primary_metric)
    recorded = float(bench_score.metrics.get(primary_metric, 0.0))
    primary_trials = bench_score.primary_trials or {}

    items: dict[str, tuple[str, float, float, bool]] = {}
    n_attempted = len(attempts)
    n_scored = 0
    for k, a in attempts.items():
        if a.get("outcome") not in SCORED_OUTCOMES:
            continue
        n_scored += 1
        dataset, source_row, trial_num = k
        p_entry = primary_trials.get(k)
        score_f = float(p_entry[0]) if p_entry is not None else 0.0
        weight_f = float(p_entry[1]) if (p_entry is not None and len(p_entry) > 1) else 1.0
        ik = f"{dataset}|{source_row}|{trial_num}"
        ck = f"{dataset}|{source_row}"
        items[ik] = (ck, score_f, weight_f, score_f >= 0.5)

    return {
        "run_dir": run_dir,
        "status": meta.get("status", "unknown"),
        "agent_timeout_clock": meta.get("agent_timeout_clock", "unknown"),
        "primary_metric": primary_metric,
        "recorded_score": round(recorded, 5),
        "n_scored": n_scored,
        "n_attempted": n_attempted,
        "items": items,
    }


def _unpack_compact_items(b_meta: dict[str, Any]) -> dict[str, tuple[str, float, float, bool]]:
    out: dict[str, tuple[str, float, float, bool]] = {}
    for ik, vals in b_meta["items"].items():
        out[ik] = (str(vals[0]), float(vals[1]), float(vals[2]), bool(vals[3]))
    return out


def _pair_two(
    a_items: dict[str, tuple[str, float, float, bool]],
    b_items: dict[str, tuple[str, float, float, bool]],
) -> dict[str, Any]:
    exact = sorted(set(a_items) & set(b_items))
    key_mode = "exact"
    pair_list: list[tuple[str, str]] = [(k, k) for k in exact]

    min_side = min(len(a_items), len(b_items))
    if min_side > 0 and len(exact) < 0.5 * min_side:
        a_suf: dict[str, list[str]] = defaultdict(list)
        b_suf: dict[str, list[str]] = defaultdict(list)
        for k in a_items:
            a_suf[k.split("|", 1)[1] if "|" in k else k].append(k)
        for k in b_items:
            b_suf[k.split("|", 1)[1] if "|" in k else k].append(k)
        suf_pairs = []
        for s in sorted(set(a_suf) & set(b_suf)):
            if len(a_suf[s]) == 1 and len(b_suf[s]) == 1:
                suf_pairs.append((a_suf[s][0], b_suf[s][0]))
        if len(suf_pairs) > len(pair_list):
            pair_list = suf_pairs
            key_mode = "source_row_trial_fallback"

    if not pair_list:
        return {"n_paired": 0, "key_mode": key_mode}

    clusters_p: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    wins = losses = both_pass = both_fail = 0
    for ak, bk in pair_list:
        ck, sa, wa, pa = a_items[ak]
        _, sb, _, pb = b_items[bk]
        clusters_p[ck][0] += sa * wa
        clusters_p[ck][1] += sb * wa
        clusters_p[ck][2] += wa
        if pa and pb:
            both_pass += 1
        elif (not pa) and (not pb):
            both_fail += 1
        elif (not pa) and pb:
            wins += 1
        else:
            losses += 1

    boot = _paired_cluster_bootstrap([(v[0], v[1], v[2]) for v in clusters_p.values()])
    p_val = _mcnemar_exact_p(wins, losses)
    return {
        "key_mode": key_mode,
        "n_paired": len(pair_list),
        "n_clusters": len(clusters_p),
        "paired_boot": boot,
        "paired_flips": {
            "both_pass": both_pass,
            "both_fail": both_fail,
            "wins": wins,
            "losses": losses,
            "net": wins - losses,
            "mcnemar_p": round(p_val, 5),
        },
    }


def _load_gz_json(s3_url: str) -> dict[str, Any]:
    fs, p = fs_factory.url_to_fs(s3_url)
    with fs.open(p, "rb") as f:
        return json.loads(gzip.decompress(f.read()).decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coord-json", default="logbooks/203-loop-regress/evidence/coord_1110_dec2026_ranking.json")
    parser.add_argument("--out-s3", default=OUT_S3)
    args = parser.parse_args()

    t0 = time.time()
    coord = json.loads(Path(args.coord_json).read_text(encoding="utf-8"))
    by_slug = {r["model_slug"]: r for r in coord["leaderboard_ge15"]}

    print("Loading pre-extracted SFT2 BF16/MXFP8 and Arm D compact indexes on 02a...", flush=True)
    baselines = _load_gz_json(BASELINES_GZ)
    armd_idx = _load_gz_json(ARMD_GZ)

    out: dict[str, Any] = {
        "elapsed_sec": 0.0,
        "families": {},
    }

    for fam in ALL_23:
        sft1_rid = by_slug[SLUGS["sft1"]]["per_family_meta"][fam]["run_id"]
        rl200_rid = by_slug[SLUGS["rl200"]]["per_family_meta"][fam]["run_id"]
        bf16_rid = by_slug[SLUGS["sft2_bf16"]]["per_family_meta"][fam]["run_id"]
        mxfp8_rid = by_slug[SLUGS["sft2_mxfp8"]]["per_family_meta"][fam]["run_id"]

        sft1_run = _scan_lightweight(f"{EVALS_ROOT_02A}/{sft1_rid}")
        rl200_run = _scan_lightweight(f"{EVALS_ROOT_02A}/{rl200_rid}")
        bf16_meta_raw = _read_raw_record(f"{EVALS_ROOT_02A}/{bf16_rid}")
        mxfp8_meta_raw = _read_raw_record(f"{EVALS_ROOT_02A}/{mxfp8_rid}")

        bf16_items = _unpack_compact_items(baselines["bf16"][fam])
        mxfp8_items = _unpack_compact_items(baselines["mxfp8_tool7200"][fam])
        armd_items = _unpack_compact_items(armd_idx["armd_mxfp8_tool7200"][fam])

        step1 = _pair_two(sft1_run["items"], bf16_items)
        step2 = _pair_two(bf16_items, mxfp8_items)
        armd_over_mxfp8 = _pair_two(mxfp8_items, armd_items)
        rl_vs_sft1 = _pair_two(sft1_run["items"], rl200_run["items"])
        rl_vs_sft2_bf16 = _pair_two(bf16_items, rl200_run["items"])

        out["families"][fam] = {
            "category": "agent" if fam in AGENT_6 else "chat",
            "protocol_meta": {
                "sft1": {"status": sft1_run["status"], "clock": sft1_run["agent_timeout_clock"], "n_scored": sft1_run["n_scored"], "n_attempted": sft1_run["n_attempted"]},
                "sft2_bf16": {"status": bf16_meta_raw.get("status"), "clock": bf16_meta_raw.get("agent_timeout_clock"), "n_scored": len(bf16_items)},
                "sft2_mxfp8": {"status": mxfp8_meta_raw.get("status"), "clock": mxfp8_meta_raw.get("agent_timeout_clock"), "n_scored": len(mxfp8_items)},
                "rl200": {"status": rl200_run["status"], "clock": rl200_run["agent_timeout_clock"], "n_scored": rl200_run["n_scored"], "n_attempted": rl200_run["n_attempted"]},
            },
            "step1_sft1_to_sft2_bf16": step1,
            "step2_sft2_bf16_to_mxfp8_7200": step2,
            "mxfp8_7200_to_armd": armd_over_mxfp8,
            "sidecar_sft1_to_rl200": rl_vs_sft1,
            "sidecar_sft2_bf16_to_rl200": rl_vs_sft2_bf16,
        }
        print(
            f"  {fam:24s} | step1={step1['paired_boot']['delta']*100:+6.2f}pp (n={step1['n_paired']}) "
            f"| step2={step2['paired_boot']['delta']*100:+6.2f}pp (n={step2['n_paired']}) "
            f"| rl_vs_sft1={rl_vs_sft1['paired_boot']['delta']*100:+6.2f}pp",
            flush=True,
        )

    out["elapsed_sec"] = round(time.time() - t0, 2)
    fs_out, out_p = fs_factory.url_to_fs(args.out_s3)
    with fs_out.open(out_p, "wb") as f:
        f.write(json.dumps(out, separators=(",", ":")).encode("utf-8"))

    print("LADDER_STEPS_BEGIN", flush=True)
    print(json.dumps(out, separators=(",", ":")), flush=True)
    print("LADDER_STEPS_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
