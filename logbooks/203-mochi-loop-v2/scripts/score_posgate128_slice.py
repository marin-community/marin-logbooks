# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""DIRECTIVE-1230-0715 Step 3 Evaluator: 3-way paired comparison on the exact same held-out
seeded source_rows across 5 families (simpleqa-verified n=400, ds-1000 n=80, gpqa-diamond n=99,
physics-verified n=120, pdbthink n=88):
  - Canonical unmodified BF16 SFT2 (marin-2026-12-10)
  - Arm H3-orth (unmodified hook, sealed dec2026)
  - Arm H3-orth-posgate128 (pos_gate_start=128, pos_gate_end=256)

Reports score, delta pp, tokens, delta tokens %, reasoning/final split, thinking-entry flips
(for SimpleQA), timeouts (for DS-1000), length stops, premature empty finals, and 3-detector loops.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, benchmark_scores, logical_samples, terminal_attempts
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_token_anomalies import _extract_item

FAMILIES = {
    "simpleqa-verified": {
        "bf16": "s3://marin-us-east-02a/marin/evals/policy-marin-2026-12-10-mochi-sft2-step404731-simpleqa-verified-44872a5d952ac8d10aa7885513429fa2-261fe732011b-a1",
        "h3": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/marin_2026_12_10/loopv2-armH3-orth-dec2026-a2-simpleqa-verified",
        "posgate": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/posgate128_slice/loopv2-armH3-orth-posgate128-simpleqa-verified",
    },
    "ds-1000": {
        "bf16": "s3://marin-us-east-02a/marin/evals/policy-marin-2026-12-10-mochi-sft2-step404731-ds-1000-633276a406f3ec57d4c176538d10380d-261fe732011b-a1",
        "h3": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/marin_2026_12_10/loopv2-armH3-orth-dec2026-ds-1000",
        "posgate": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/posgate128_slice/loopv2-armH3-orth-posgate128-ds-1000",
    },
    "gpqa-diamond": {
        "bf16": "s3://marin-us-east-02a/marin/evals/policy-marin-2026-12-10-mochi-sft2-step404731-gpqa-diamond-e54e1d1c0c563ff5c976b70cb707e2be-261fe732011b-a1",
        "h3": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/marin_2026_12_10/loopv2-armH3-orth-dec2026-gpqa-diamond",
        "posgate": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/posgate128_slice/loopv2-armH3-orth-posgate128-gpqa-diamond",
    },
    "physics-verified": {
        "bf16": "s3://marin-us-east-02a/marin/evals/policy-marin-2026-12-10-mochi-sft2-step404731-physics-verified-852c652524f382756477e5b63b96272e-261fe732011b-a1",
        "h3": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/marin_2026_12_10/loopv2-armH3-orth-dec2026-a2-physics-verified",
        "posgate": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/posgate128_slice/loopv2-armH3-orth-posgate128-physics-verified",
    },
    "pdbthink": {
        "bf16": "s3://marin-us-east-02a/marin/evals/policy-marin-2026-12-10-mochi-sft2-step404731-pdbthink-404c032f48e2964f95958a9934c545ea-261fe732011b-a1",
        "h3": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/marin_2026_12_10/loopv2-armH3-orth-dec2026-pdbthink",
        "posgate": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/posgate128_slice/loopv2-armH3-orth-posgate128-pdbthink",
    },
}

OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/diagnostics/posgate128_slice_report.json"


def _resolve_bf16_uri(fam: str, fallback: str) -> str:
    """Resolve canonical BF16 baseline URI from loop-regress Pass 12 report if available."""
    fs, p = fs_factory.url_to_fs("s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/h3orth_23fam_pass12.json")
    if fs.exists(p):
        with fs.open(p, "rb") as f:
            d = json.loads(f.read().decode("utf-8"))
        for fam_entry in (d.get("families") or {}).values():
            if fam_entry.get("family") == fam or fam_entry.get("name") == fam:
                b = fam_entry.get("baseline_run_dir") or fam_entry.get("bf16_run_dir")
                if b:
                    return str(b)
    return fallback


def _scan_subset(run_dir: str, filter_srs: set[str] | None = None) -> dict[str, dict[str, Any]]:
    run_dir = run_dir.rstrip("/")
    results_path = f"{run_dir}/results"
    fs_r, rec_p = fs_factory.url_to_fs(f"{run_dir}/record.json")
    if fs_r.exists(rec_p):
        rec = read_record(f"{run_dir}/record.json")
        if rec.results_path:
            results_path = rec.results_path
    rv = ReadView(results_path)
    atts = terminal_attempts(rv)
    scores_map = benchmark_scores(rv, include_trials=True)
    _, bench_score = max(scores_map.items(), key=lambda kv: kv[1].coverage.n_scored)
    primary_trials = bench_score.primary_trials or {}
    samples_by_key = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(rv)}

    scored_keys = [
        k
        for k, a in sorted(atts.items())
        if a.get("outcome") in SCORED_OUTCOMES and (filter_srs is None or str(k[1]) in filter_srs)
    ]
    bnames = [atts[k]["result_blob"] for k in scored_keys if atts[k].get("result_blob")]
    blobs: dict[str, bytes] = {}
    for i in range(0, len(bnames), 256):
        blobs.update(rv.read_blobs(bnames[i : i + 256]))

    items: dict[str, dict[str, Any]] = {}
    for k in scored_keys:
        att = atts[k]
        dataset, source_row, trial_num = k
        sample = samples_by_key.get((f"{dataset}/{trial_num}/{att['retry']}", att["task_id"])) or {}
        raw_obj = json.loads(blobs[att["result_blob"]]) if att.get("result_blob") in blobs else None
        pe = primary_trials.get(k)
        score = float(pe[0]) if isinstance(pe, (tuple, list)) else (float(pe) if pe is not None else float(sample.get("score", 0.0) or 0.0))
        it = _extract_item(k, att, sample, raw_obj, score)
        # Match by (source_row, trial_num) so dataset hash differences across sliced corpora still pair 1-to-1!
        items[f"{source_row}|{trial_num}"] = it
    return items


def _arm_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
    toks = [x["resp_tokens"] for x in items]
    return {
        "n": len(items),
        "score_pct": round(100.0 * float(np.mean([x["score"] for x in items])), 2),
        "total_tokens": int(sum(toks)),
        "mean_tokens": round(float(np.mean(toks)), 1),
        "p50_tokens": round(float(np.percentile(toks, 50)), 1),
        "p95_tokens": round(float(np.percentile(toks, 95)), 1),
        "thinking_rate_pct": round(100.0 * sum(1 for x in items if x["reasoning_tokens"] > 0) / max(1, len(items)), 2),
        "mean_reasoning_tokens": round(float(np.mean([x["reasoning_tokens"] for x in items])), 1),
        "mean_final_tokens": round(float(np.mean([x["final_tokens"] for x in items])), 1),
        "len_stops": sum(1 for x in items if x["is_length_stop"]),
        "timeouts": sum(1 for x in items if x["is_timeout"]),
        "empty_finals": sum(1 for x in items if x["empty_final"] and not x["is_length_stop"] and not x["is_timeout"]),
        "loop_strict": sum(1 for x in items if x["loop_strict"]),
        "loop_skyrl": sum(1 for x in items if x["loop_skyrl"]),
        "loop_jais": sum(1 for x in items if x["loop_jais"]),
    }


def main() -> int:
    configure_coreweave_s3()
    # Discover exact canonical BF16 run dirs from s3://marin-us-east-02a/marin/evals/ via pass12 json if present
    pass12_bf16: dict[str, str] = {}
    fs_p, p_p = fs_factory.url_to_fs("s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/h3orth_23fam_pass12.json")
    if fs_p.exists(p_p):
        with fs_p.open(p_p, "rb") as f:
            p12 = json.loads(f.read().decode("utf-8"))
        for k, v in (p12.get("families") or {}).items():
            if isinstance(v, dict):
                uri = v.get("baseline_dir") or v.get("bf16_dir") or v.get("base_dir") or (v.get("baseline") or {}).get("run_dir")
                if uri:
                    pass12_bf16[k] = str(uri)

    report: dict[str, Any] = {"families": {}}
    for fam, spec in FAMILIES.items():
        fs_pg, pg_rec = fs_factory.url_to_fs(f"{spec['posgate']}/results")
        if not fs_pg.exists(pg_rec):
            print(f"[skip] {fam}: posgate results not found yet at {spec['posgate']}", flush=True)
            continue
        pg_items = _scan_subset(spec["posgate"])
        if not pg_items:
            print(f"[skip] {fam}: 0 scored posgate items yet", flush=True)
            continue
        srs = {k.split("|", 1)[0] for k in pg_items}
        h3_items = _scan_subset(spec["h3"], filter_srs=srs)

        bf16_uri = pass12_bf16.get(fam, spec["bf16"])
        fs_b, b_p = fs_factory.url_to_fs(f"{bf16_uri}/results")
        if not fs_b.exists(b_p):
            # Auto-discover canonical BF16 run dir in 02a
            fs_02, p_02 = fs_factory.url_to_fs("s3://marin-us-east-02a/marin/evals")
            matches = [
                f"s3://{m}"
                for m in fs_02.ls(p_02, detail=False)
                if f"policy-marin-2026-12-10-mochi-sft2-step404731-{fam}-" in m and m.endswith("-a1")
            ]
            if matches:
                bf16_uri = sorted(matches)[-1]
        bf16_items = _scan_subset(bf16_uri, filter_srs=srs)

        shared = sorted(set(pg_items) & set(h3_items) & set(bf16_items))
        st_b = _arm_stats([bf16_items[k] for k in shared])
        st_h = _arm_stats([h3_items[k] for k in shared])
        st_p = _arm_stats([pg_items[k] for k in shared])

        # Thinking flips vs BF16
        h3_bN_hT = sum(1 for k in shared if bf16_items[k]["reasoning_tokens"] == 0 and h3_items[k]["reasoning_tokens"] > 0)
        pg_bN_hT = sum(1 for k in shared if bf16_items[k]["reasoning_tokens"] == 0 and pg_items[k]["reasoning_tokens"] > 0)
        h3_bT_hN = sum(1 for k in shared if bf16_items[k]["reasoning_tokens"] > 0 and h3_items[k]["reasoning_tokens"] == 0)
        pg_bT_hN = sum(1 for k in shared if bf16_items[k]["reasoning_tokens"] > 0 and pg_items[k]["reasoning_tokens"] == 0)

        fam_rep = {
            "n_paired": len(shared),
            "bf16": st_b,
            "h3_orth": st_h,
            "posgate128": st_p,
            "delta_h3_vs_bf16_pp": round(st_h["score_pct"] - st_b["score_pct"], 2),
            "delta_pg_vs_bf16_pp": round(st_p["score_pct"] - st_b["score_pct"], 2),
            "delta_pg_vs_h3_pp": round(st_p["score_pct"] - st_h["score_pct"], 2),
            "delta_h3_vs_bf16_tok_pct": round(100.0 * (st_h["total_tokens"] - st_b["total_tokens"]) / max(1, st_b["total_tokens"]), 2),
            "delta_pg_vs_bf16_tok_pct": round(100.0 * (st_p["total_tokens"] - st_b["total_tokens"]) / max(1, st_b["total_tokens"]), 2),
            "delta_pg_vs_h3_tok_pct": round(100.0 * (st_p["total_tokens"] - st_h["total_tokens"]) / max(1, st_h["total_tokens"]), 2),
            "think_flips_vs_bf16": {
                "h3_bN_to_T": h3_bN_hT,
                "h3_bT_to_N": h3_bT_hN,
                "pg_bN_to_T": pg_bN_hT,
                "pg_bT_to_N": pg_bT_hN,
            },
        }
        report["families"][fam] = fam_rep
        print(
            f"[3way] {fam:18s} n={len(shared):4d} | score: BF16 {st_b['score_pct']:5.2f}% | H3 {st_h['score_pct']:5.2f}% ({fam_rep['delta_h3_vs_bf16_pp']:+5.2f}) | "
            f"PG128 {st_p['score_pct']:5.2f}% ({fam_rep['delta_pg_vs_bf16_pp']:+5.2f}) | "
            f"tok vs BF16: H3 {fam_rep['delta_h3_vs_bf16_tok_pct']:+6.1f}% -> PG128 {fam_rep['delta_pg_vs_bf16_tok_pct']:+6.1f}% | "
            f"bN->T: H3 {h3_bN_hT} -> PG128 {pg_bN_hT} | loops(strict): {st_b['loop_strict']}/{st_h['loop_strict']}/{st_p['loop_strict']}",
            flush=True,
        )

    fs_o, o_p = fs_factory.url_to_fs(OUT_S3)
    with fs_o.open(o_p, "wb") as f:
        f.write(json.dumps(report, indent=2).encode("utf-8"))
    print("POSGATE128_REPORT_BEGIN", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print("POSGATE128_REPORT_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
