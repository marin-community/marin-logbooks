# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build the complete-generation panel for Item 5 (F2 observation-only probe audit).

Extracts complete generations (prompt + full response token IDs, capped at max_eval_len=24576)
from archived #198 FineStore outputs on cw-us-east-08a:
  - clean_arm0: ALL complete non-repeating, non-length-stop Arm 0 responses across the 4 core benchmarks
  - benign_arc_grid: ALL benign finished Arm D ARC-AGI-2 grid responses (exact-repeat hit, !length_stop, !#115)
  - real_loop_arm0: Stratified sample of 64 real runaway strict Arm 0 loops (short, medium, >2048)

Writes gzipped JSONL to s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/item5_obs/panel_v1.jsonl.gz.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, logical_samples, terminal_attempts
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item1_audit_0CD import _cheap_115_strict
from loop_onset import detect_strict_loop
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer, reconstruct_tokens

RECORDS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1"
OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/item5_obs/panel_v1.jsonl.gz"
BENCHMARKS = ("genomeqa", "arc-agi-2", "ifbench", "gpqa-diamond")


def _extract_arm_traces(arm: str, benches: tuple[str, ...], tok: Any, max_eval_len: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bench in benches:
        run_id = f"loopinterp-{arm}-{bench}"
        run_dir = f"{RECORDS_PREFIX}/{run_id}"
        rec = read_record(f"{run_dir}/record.json")
        reader = ReadView(rec.results_path or f"{run_dir}/results")
        attempts = terminal_attempts(reader)
        samples_by_key = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}
        scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]
        blob_names = [attempts[k]["result_blob"] for k in scored_keys if attempts[k].get("result_blob")]
        blobs: dict[str, bytes] = {}
        for i in range(0, len(blob_names), 256):
            try:
                blobs.update(reader.read_blobs(blob_names[i : i + 256]))
            except Exception:
                pass
        cap = 65536 if bench == "genomeqa" else 131072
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
            prompt_ids, resp_ids, _, resp_text = reconstruct_tokens(tok, sample, raw_obj)
            if not resp_ids:
                continue
            if not resp_text:
                resp_text = tok.decode(resp_ids, skip_special_tokens=False)
            comp_tok = attempt.get("completion_tokens")
            n_tok = int(comp_tok) if comp_tok is not None else len(resp_ids)
            fr = str(attempt.get("stop_reason") or sample.get("finish_reason") or "unknown")
            is_len = (fr == "length") or (n_tok >= cap - 64)
            cheap = _cheap_115_strict(resp_text)
            m = detect_strict_loop(resp_ids)

            full_ids = prompt_ids + resp_ids
            if len(full_ids) > max_eval_len:
                # For real loops, make sure onset + at least 512 in-loop tokens fit inside max_eval_len
                if m is not None and (len(prompt_ids) + m.onset_resp + 512) > max_eval_len:
                    # Keep full prompt if possible, else trim left of prompt; here skip if onset exceeds budget
                    continue
                full_ids = full_ids[:max_eval_len]
            rows.append(
                {
                    "arm": arm,
                    "benchmark": bench,
                    "item_key": f"{dataset}|{source_row}|{trial_num}",
                    "prompt_len": len(prompt_ids),
                    "resp_len": len(full_ids) - len(prompt_ids),
                    "eval_len": len(full_ids),
                    "orig_resp_len": len(resp_ids),
                    "is_length_stop": is_len,
                    "cheap_115": cheap,
                    "has_exact_repeat": m is not None,
                    "onset_resp": int(m.onset_resp) if m is not None else -1,
                    "period": int(m.period) if m is not None else 0,
                    "eval_token_ids": full_ids,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-s3", default=OUT_S3)
    parser.add_argument("--max-eval-len", type=int, default=24576)
    parser.add_argument("--max-clean", type=int, default=240)
    parser.add_argument("--max-loops", type=int, default=64)
    args = parser.parse_args()

    t0 = time.monotonic()
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/item5_tok"))

    arm0_rows = _extract_arm_traces("arm0-baseline", BENCHMARKS, tok, args.max_eval_len)
    armD_arc = _extract_arm_traces("armD-pushpull-L46", ("arc-agi-2",), tok, args.max_eval_len)

    clean_all = [r for r in arm0_rows if not r["has_exact_repeat"] and not r["is_length_stop"] and not r["cheap_115"]]
    benign_arc = [r for r in armD_arc if r["has_exact_repeat"] and not r["is_length_stop"] and not r["cheap_115"]]
    real_loops = [r for r in arm0_rows if r["has_exact_repeat"] and (r["is_length_stop"] or r["cheap_115"])]

    rng = random.Random(20261229)
    rng.shuffle(clean_all)
    clean_sel = clean_all[: args.max_clean]

    # Stratify real loops across period buckets (short, medium, >2048)
    by_b: dict[str, list[dict[str, Any]]] = {"le64": [], "mid": [], "gt2k": []}
    for r in real_loops:
        p = r["period"]
        if p <= 64:
            by_b["le64"].append(r)
        elif p <= 2048:
            by_b["mid"].append(r)
        else:
            by_b["gt2k"].append(r)
    loop_sel: list[dict[str, Any]] = []
    for k, cap_k in (("gt2k", 24), ("mid", 28), ("le64", 12)):
        rng.shuffle(by_b[k])
        loop_sel.extend(by_b[k][:cap_k])
    loop_sel = loop_sel[: args.max_loops]

    panel: list[dict[str, Any]] = []
    for grp, lst in (("clean_arm0", clean_sel), ("benign_arc_grid", benign_arc), ("real_loop_arm0", loop_sel)):
        for r in lst:
            r = dict(r)
            r["group"] = grp
            panel.append(r)

    for idx, r in enumerate(panel):
        r["trace_idx"] = idx

    lines = "\n".join(json.dumps(r) for r in panel).encode("utf-8")
    gz = gzip.compress(lines, compresslevel=6)
    fs, p = fs_factory.url_to_fs(args.out_s3)
    with fs.open(p, "wb") as f:
        f.write(gz)

    counts = Counter(r["group"] for r in panel)
    by_bench = Counter((r["group"], r["benchmark"]) for r in panel)
    tot_resp_tok = sum(r["resp_len"] for r in panel)
    summary = {
        "out_s3": args.out_s3,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_total": len(panel),
        "total_response_tokens": tot_resp_tok,
        "group_counts": dict(counts),
        "group_bench_counts": {f"{g}|{b}": c for (g, b), c in sorted(by_bench.items())},
        "avail_counts": {"clean_arm0": len(clean_all), "benign_arc_grid": len(benign_arc), "real_loop_arm0": len(real_loops)},
    }
    print("ITEM5_PANEL_BEGIN")
    print(json.dumps(summary, indent=2))
    print("ITEM5_PANEL_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
