# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Live & sealed scorer for loop-sae (Arm F1) arms paired against Arm 0, Arm D, and F2.

Skips unstarted benchmarks gracefully, records exact period=1 counts, empty non-length-stop
finals, per-item regressions (ready to hand to loop-regress), and wall-clock throughput from
FineStore records/attempts.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, logical_samples, terminal_attempts
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "203-mochi-loop-v2" / "scripts"))
from score_loops import extract_finish_reason, paired_comparison, score_one_run
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer, reconstruct_tokens


def _parse_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _extra_run_stats(run_dir: str, benchmark: str, tokenizer: Any) -> dict[str, Any]:
    run_dir = run_dir.rstrip("/")
    wall_s = None
    inf_tps = None
    inf_wall_s = None
    inf_gen_tok = None
    inf_prompt_tok = None
    results_dir = f"{run_dir}/results"
    try:
        rec = read_record(f"{run_dir}/record.json")
        if rec.results_path:
            results_dir = str(rec.results_path)
        if rec.timing is not None:
            t0 = _parse_iso(rec.timing.started_at)
            t1 = _parse_iso(rec.timing.finished_at)
            if t0 is not None and t1 is not None and t1 > t0:
                wall_s = round(t1 - t0, 1)
        if rec.inference_metrics is not None:
            im = rec.inference_metrics
            inf_tps = round(float(im.generation_tokens_per_second), 1)
            inf_wall_s = round(float(im.wall_time_seconds), 1)
            inf_gen_tok = int(im.generation_tokens)
            inf_prompt_tok = int(im.prompt_tokens)
    except Exception:
        pass

    cap = 65536 if benchmark == "genomeqa" else 131072
    reader = ReadView(results_dir)
    attempts = terminal_attempts(reader)
    scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]
    samples_by_key = {(row["trial_id"], row["doc_id"]): row for row in logical_samples(reader)}
    blob_names = [attempts[k]["result_blob"] for k in scored_keys if attempts[k].get("result_blob")]
    blobs: dict[str, bytes] = {}
    for i in range(0, len(blob_names), 256):
        try:
            blobs.update(reader.read_blobs(blob_names[i : i + 256]))
        except Exception:
            pass

    tot_comp_tok = 0
    premature_eot_no_end_think = 0
    empty_after_end_think = 0
    for k in scored_keys:
        a = attempts[k]
        dataset, _, trial_num = k
        trial_id_str = f"{dataset}/{trial_num}/{a['retry']}"
        sample = samples_by_key.get((trial_id_str, a["task_id"]))
        raw_obj = None
        bname = a.get("result_blob")
        if bname and bname in blobs:
            try:
                raw_obj = json.loads(blobs[bname])
            except Exception:
                raw_obj = None
        resp_ids: list[int] = []
        resp_text = ""
        if sample is not None:
            _, resp_ids, _, resp_text = reconstruct_tokens(tokenizer, sample, raw_obj)
            if not resp_text and resp_ids:
                resp_text = tokenizer.decode(resp_ids, skip_special_tokens=False)
        comp_tok = a.get("completion_tokens")
        n_tok = int(comp_tok) if comp_tok is not None else len(resp_ids)
        tot_comp_tok += n_tok
        fr = str(a.get("stop_reason") or (extract_finish_reason(sample, raw_obj) if sample else "unknown")).lower()
        if fr == "length" or n_tok >= cap - 64:
            continue
        if "<|end_think|>" in resp_text:
            tail = resp_text.split("<|end_think|>", 1)[1]
            if not tail.replace("<|eot_id|>", "").replace("<|end_of_text|>", "").strip():
                empty_after_end_think += 1
        elif "</think>" in resp_text:
            tail = resp_text.split("</think>", 1)[1]
            if not tail.strip():
                empty_after_end_think += 1
        else:
            premature_eot_no_end_think += 1

    return {
        "wall_sec": wall_s,
        "total_completion_tokens": tot_comp_tok,
        "agg_tok_per_sec": round(tot_comp_tok / wall_s, 1) if (wall_s and wall_s > 0) else None,
        "vllm_gen_tok_per_sec": inf_tps,
        "vllm_wall_sec": inf_wall_s,
        "vllm_gen_tokens": inf_gen_tok,
        "vllm_prompt_tokens": inf_prompt_tok,
        "premature_eot_no_end_think_non_len": premature_eot_no_end_think,
        "empty_after_end_think_non_len": empty_after_end_think,
        "empty_final_non_len_total": premature_eot_no_end_think + empty_after_end_think,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-json", required=True)
    parser.add_argument("--references", default="arm0,armD")
    parser.add_argument("--out-s3", default=None)
    args = parser.parse_args()

    manifest: dict[str, dict[str, str]] = json.loads(Path(args.manifest_json).read_text())
    refs = [r.strip() for r in args.references.split(",") if r.strip()]
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/loopsae_tok"))

    results: dict[str, dict[str, Any]] = {}
    trials_map: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for arm, bmap in manifest.items():
        per_b: dict[str, Any] = {}
        for bench, rdir in bmap.items():
            try:
                res = score_one_run(rdir, bench, tok, allow_incomplete=True)
            except Exception as e:
                per_b[bench] = {"status": "unavailable", "error": str(e)[:120], "n_scored": 0}
                continue
            trials = res.pop("trials")
            if not trials:
                per_b[bench] = {"status": res.get("status", "empty"), "n_scored": 0}
                continue
            trials_map[(arm, bench)] = trials
            p1_cnt = sum(1 for t in trials if t["strict"] and t["period"] == 1)
            empty_non_len = sum(1 for t in trials if (not t["length_stop"]) and t["resp_len"] <= 2)
            res["p_eq_1_count"] = p1_cnt
            res["empty_non_len_count"] = empty_non_len
            try:
                res["perf"] = _extra_run_stats(rdir, bench, tok)
            except Exception as exc:
                res["perf"] = {"error": str(exc)[:160]}
            per_b[bench] = res
        results[arm] = per_b

    paired: dict[str, dict[str, Any]] = {}
    regressions: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for ref in refs:
        if ref not in results:
            continue
        paired[ref] = {}
        if ref in ("arm0", "arm0-strat"):
            regressions[ref] = {}
        for arm in manifest:
            if arm == ref:
                continue
            per_b: dict[str, Any] = {}
            arm_regs: list[dict[str, Any]] = []
            for bench in manifest[arm]:
                if (ref, bench) not in trials_map or (arm, bench) not in trials_map:
                    continue
                bt = trials_map[(ref, bench)]
                tt = trials_map[(arm, bench)]
                per_b[bench] = paired_comparison(bt, tt)
                if ref in ("arm0", "arm0-strat"):
                    bm = {t["key"]: t for t in bt}
                    for t in tt:
                        b = bm.get(t["key"])
                        if b is not None and b["score"] >= 0.5 and t["score"] < 0.5:
                            arm_regs.append(
                                {
                                    "bench": bench,
                                    "key": t["key"],
                                    "base_strict": b["strict"],
                                    "treat_strict": t["strict"],
                                    "treat_period": t["period"],
                                    "treat_len_stop": t["length_stop"],
                                    "treat_len": t["resp_len"],
                                    "treat_fr": t["finish_reason"],
                                }
                            )
            paired[ref][arm] = per_b
            if ref in ("arm0", "arm0-strat"):
                regressions[ref][arm] = arm_regs

    out = {"arms": results, "paired_vs_ref": paired, "arm0_regressions": regressions}
    payload = json.dumps(out, indent=2)
    if args.out_s3:
        fs, path = fs_factory.url_to_fs(args.out_s3)
        with fs.open(path, "wb") as f:
            f.write(payload.encode("utf-8"))
    print("LOOPSAE_LIVE_SCORE_BEGIN")
    print(payload)
    print("LOOPSAE_LIVE_SCORE_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
