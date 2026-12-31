#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Compute canonical #198/#203 strict-loop metrics across all 23 December-policy families for one stage.

Uses the exact pinned #198 loop_onset.detect_strict_loop (blob bf284e3b54dc5f452f9cefd3424f8348776df2b9,
commit 46631050673eb899177abe29ab31f0bd0da8ea25) on reconstructed Mochi SFT2 token IDs:
  - exact_198:      detect_strict_loop(resp_ids, max_period=4096, min_repeats=3.0, min_run_tokens=64) is not None
  - runaway_strict: exact_198 and (is_length_stop or _cheap_115_strict(resp_text))
  - cheap_115:      _cheap_115_strict(resp_text)
  - length_stop:    (stop_reason == "length") or (n_turns == 1 and n_tok >= cap - 64)
  - period buckets: p_le_64, p_65_2048, p_gt_2048
  - onset relative to pos_gate=[128, 256] (both response-relative and full KV prompt+resp)

Zero GPUs, read-only on existing FineStore eval archives.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.rollout_results import SCORED_OUTCOMES, benchmark_scores, logical_samples, terminal_attempts
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_arms import _cheap_115_strict
from audit_mxfp8_23fam import BENCH_CAPS, _extract_fields_notok
from loop_onset import detect_strict_loop
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer

EVALS_ROOT_02A = "s3://marin-us-east-02a/marin/evals"

STAGE_SLUGS = {
    "s1_sft1": "mochi-sft-step400407",
    "s2_sft2_bf16": "mochi-sft2-step404731",
    "s3_sft2_mxfp8": "mochi-sft2-step404731-mxfp8",
    "sidecar_rl200": "mochi-sft-step400407-big-mochi-rl-step200",
    "sidecar_armd": "mochi-sft2-step404731-loopfix-armd-mxfp8",
}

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


def _scan_family(
    fam: str,
    run_dir: str,
    category: str,
    tokenizer: Any,
    *,
    export_item_keys: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    cap = BENCH_CAPS.get(fam, 131072)
    results_path = f"{run_dir.rstrip('/')}/results"
    rec_url = f"{run_dir.rstrip('/')}/record.json"
    try:
        fs, rpath = fs_factory.url_to_fs(rec_url)
        if fs.exists(rpath):
            with fs.open(rpath, "rb") as rf:
                raw_rec = json.loads(rf.read().decode("utf-8"))
            if raw_rec.get("results_path"):
                results_path = raw_rec["results_path"]
    except Exception:
        pass

    reader = ReadView(results_path)
    attempts = terminal_attempts(reader)
    scores_map = benchmark_scores(reader, include_trials=True)
    _, bench_score = max(scores_map.items(), key=lambda kv: kv[1].coverage.n_scored)
    primary_trials = bench_score.primary_trials or {}
    samples_by_key = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}

    scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]
    blob_names = [attempts[k]["result_blob"] for k in scored_keys if attempts[k].get("result_blob")]
    blobs: dict[str, bytes] = {}
    for i in range(0, len(blob_names), 256):
        try:
            blobs.update(reader.read_blobs(blob_names[i : i + 256]))
        except Exception:
            pass

    n_eval = 0
    n_exact = 0
    n_runaway = 0
    n_cheap115 = 0
    n_len = 0
    n_runaway_len = 0
    n_runaway_correct = 0
    n_exact_correct = 0
    buckets_runaway: Counter[str] = Counter()
    buckets_exact: Counter[str] = Counter()
    onset_resp_lt128 = 0
    onset_resp_128_255 = 0
    onset_resp_ge256 = 0
    onset_abs_lt128 = 0
    onset_abs_128_255 = 0
    onset_abs_ge256 = 0
    exported: dict[str, dict[str, Any]] = {}

    for k in scored_keys:
        attempt = attempts[k]
        dataset, source_row, trial_num = k
        sample = samples_by_key.get((f"{dataset}/{trial_num}/{attempt['retry']}", attempt["task_id"]))
        if sample is None:
            continue
        raw_obj = None
        bname = attempt.get("result_blob")
        if bname and bname in blobs:
            try:
                raw_obj = json.loads(blobs[bname])
            except Exception:
                raw_obj = None

        tf = _extract_fields_notok(sample, raw_obj)
        resp_text = tf["resp_text"]
        comp_tok = attempt.get("completion_tokens")
        fr = str(attempt.get("stop_reason") or sample.get("finish_reason") or "unknown")
        prompt_tok = int(attempt.get("prompt_tokens") or len(tf["prompt_ids"]) or 0)

        # Use stored token IDs when present; otherwise reconstruct via Mochi SFT2 tokenizer (exact #198 procedure)
        if tf["resp_ids"]:
            resp_ids = tf["resp_ids"]
            tok_src = "exact_rollout"
        else:
            resp_ids = tokenizer(resp_text, add_special_tokens=False)["input_ids"] if resp_text else []
            tok_src = "retokenized"

        n_tok = int(comp_tok) if comp_tok is not None else len(resp_ids)
        is_len = (fr == "length") or (tf["n_turns"] == 1 and n_tok >= cap - 64)
        is_cheap = _cheap_115_strict(resp_text)
        m = detect_strict_loop(resp_ids) if len(resp_ids) >= 65 else None
        is_exact = m is not None
        is_runaway = is_exact and (is_len or is_cheap)

        p_entry = primary_trials.get(k)
        score_f = float(p_entry[0]) if p_entry is not None else 0.0
        passed = score_f >= 0.5

        n_eval += 1
        n_len += int(is_len)
        n_cheap115 += int(is_cheap)
        n_exact += int(is_exact)
        n_runaway += int(is_runaway)
        if is_exact:
            pb = "p_le_64" if m.period <= 64 else ("p_65_2048" if m.period <= 2048 else "p_gt_2048")
            buckets_exact[pb] += 1
            if passed:
                n_exact_correct += 1
        if is_runaway:
            pb = "p_le_64" if m.period <= 64 else ("p_65_2048" if m.period <= 2048 else "p_gt_2048")
            buckets_runaway[pb] += 1
            if is_len:
                n_runaway_len += 1
            if passed:
                n_runaway_correct += 1
            if m.onset_resp < 128:
                onset_resp_lt128 += 1
            elif m.onset_resp < 256:
                onset_resp_128_255 += 1
            else:
                onset_resp_ge256 += 1
            abs_p = prompt_tok + m.onset_resp
            if abs_p < 128:
                onset_abs_lt128 += 1
            elif abs_p < 256:
                onset_abs_128_255 += 1
            else:
                onset_abs_ge256 += 1

        ik = f"{dataset}|{source_row}|{trial_num}"
        if export_item_keys is not None and ik in export_item_keys:
            exported[ik] = {
                "tok_src": tok_src,
                "n_resp_ids": len(resp_ids),
                "is_length_stop": is_len,
                "cheap_115": is_cheap,
                "exact_198": is_exact,
                "runaway_strict": is_runaway,
                "period": int(m.period) if m else None,
                "onset_resp": int(m.onset_resp) if m else None,
                "abs_kv_onset": int(prompt_tok + m.onset_resp) if (m and prompt_tok > 0) else None,
                "run_len": int(m.run_len) if m else None,
                "n_repeats": float(m.n_repeats) if m else None,
                "reaches_end": bool(m.reaches_end) if m else None,
            }

    del blobs, samples_by_key, attempts
    gc.collect()

    denom = max(1, n_eval)
    summary = {
        "category": category,
        "run_dir": run_dir,
        "n_scored": n_eval,
        "exact_198_count": n_exact,
        "exact_198_rate": round(n_exact / denom, 5),
        "runaway_strict_count": n_runaway,
        "runaway_strict_rate": round(n_runaway / denom, 5),
        "cheap_115_count": n_cheap115,
        "cheap_115_rate": round(n_cheap115 / denom, 5),
        "length_stop_count": n_len,
        "length_stop_rate": round(n_len / denom, 5),
        "runaway_length_stop_count": n_runaway_len,
        "runaway_correct_count": n_runaway_correct,
        "exact_correct_count": n_exact_correct,
        "period_buckets_runaway": dict(buckets_runaway),
        "period_buckets_exact": dict(buckets_exact),
        "runaway_onset_resp": {"lt128": onset_resp_lt128, "128_255": onset_resp_128_255, "ge256": onset_resp_ge256},
        "runaway_onset_abs": {"lt128": onset_abs_lt128, "128_255": onset_abs_128_255, "ge256": onset_abs_ge256},
    }
    return summary, exported


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["s1_sft1", "s2_sft2_bf16", "s3_sft2_mxfp8", "s4_snappy", "sidecar_rl200", "sidecar_armd"])
    parser.add_argument("--out-s3", required=True)
    parser.add_argument("--export-sample-keys-json", default="", help="Optional JSON containing sample100 item_keys to export exact #198 match details")
    args = parser.parse_args()

    t0 = time.time()
    print(f"Downloading Mochi SFT2 tokenizer from {MOCHI_SFT2_HF_S3}...", flush=True)
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/strict198_tok"))

    export_keys: set[str] | None = None
    if args.export_sample_keys_json:
        raw_sk = json.loads(Path(args.export_sample_keys_json).read_text())
        export_keys = {x["item_key"] for x in raw_sk.get("sample100", [])}

    if args.stage == "s4_snappy":
        p36 = json.loads(Path("logbooks/203-loop-regress/evidence/posgate128_pass36.json").read_text())
        fam_dirs = {f: (p36["families"][f]["edit_run_dir"], p36["families"][f]["category"]) for f in ALL_23}
    else:
        coord = json.loads(Path("logbooks/203-loop-regress/evidence/coord_1110_dec2026_ranking.json").read_text())
        by_slug = {r["model_slug"]: r for r in coord["leaderboard_ge15"]}
        meta = by_slug[STAGE_SLUGS[args.stage]]["per_family_meta"]
        fam_dirs = {f: (f"{EVALS_ROOT_02A}/{meta[f]['run_id']}", "agent" if f in AGENT_6 else "chat") for f in ALL_23}

    families: dict[str, Any] = {}
    exported_items: dict[str, dict[str, Any]] = {}
    for fam in ALL_23:
        rdir, cat = fam_dirs[fam]
        s, exp = _scan_family(fam, rdir, cat, tok, export_item_keys=export_keys)
        families[fam] = s
        exported_items.update(exp)
        print(
            f"  {fam:24s} ({cat:5s}) | runaway={s['runaway_strict_rate']*100:5.2f}% ({s['runaway_strict_count']:4d}/{s['n_scored']:4d}) "
            f"| exact198={s['exact_198_rate']*100:5.2f}% | cheap115={s['cheap_115_rate']*100:5.2f}% | len={s['length_stop_rate']*100:5.2f}%",
            flush=True,
        )

    def _agg(cat_filter: str | None) -> dict[str, Any]:
        sub = [v for v in families.values() if cat_filter is None or v["category"] == cat_filter]
        n = len(sub)
        return {
            "n_families": n,
            "n_scored": sum(v["n_scored"] for v in sub),
            "runaway_strict_macro": round(sum(v["runaway_strict_rate"] for v in sub) / n, 5),
            "exact_198_macro": round(sum(v["exact_198_rate"] for v in sub) / n, 5),
            "cheap_115_macro": round(sum(v["cheap_115_rate"] for v in sub) / n, 5),
            "length_stop_macro": round(sum(v["length_stop_rate"] for v in sub) / n, 5),
            "runaway_strict_total": sum(v["runaway_strict_count"] for v in sub),
            "runaway_len_total": sum(v["runaway_length_stop_count"] for v in sub),
            "runaway_correct_total": sum(v["runaway_correct_count"] for v in sub),
            "runaway_onset_resp": {
                k: sum(v["runaway_onset_resp"][k] for v in sub) for k in ("lt128", "128_255", "ge256")
            },
            "runaway_onset_abs": {
                k: sum(v["runaway_onset_abs"][k] for v in sub) for k in ("lt128", "128_255", "ge256")
            },
            "period_buckets_runaway": {
                k: sum(v["period_buckets_runaway"].get(k, 0) for v in sub) for k in ("p_le_64", "p_65_2048", "p_gt_2048")
            },
        }

    out = {
        "stage": args.stage,
        "detector": "loop_onset.detect_strict_loop (pinned #198 commit 46631050673, blob bf284e3b54dc5f452f9cefd3424f8348776df2b9) + runaway filter (length_stop or cheap_115)",
        "elapsed_sec": round(time.time() - t0, 2),
        "all23": _agg(None),
        "chat17": _agg("chat"),
        "agent6": _agg("agent"),
        "families": families,
        "exported_sample_items": exported_items,
    }

    fs_out, out_p = fs_factory.url_to_fs(args.out_s3)
    with fs_out.open(out_p, "wb") as f:
        f.write(json.dumps(out, separators=(",", ":")).encode("utf-8"))

    print("STRICT198_BEGIN", flush=True)
    print(json.dumps(out, separators=(",", ":")), flush=True)
    print("STRICT198_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
