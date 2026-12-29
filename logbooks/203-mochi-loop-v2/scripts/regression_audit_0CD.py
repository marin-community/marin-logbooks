# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""TOP PRIORITY (DIRECTIVE-1229-1010): Exhaustive zero-compute regression audit of Arm C and Arm D vs Arm 0.

Examines EVERY baseline-correct, non-repeating trial lost by Arm C (3-head) and Arm D (6-head)
on the archived #198 FineStore eval outputs (genomeqa, arc-agi-2, ifbench, gpqa-diamond).

For each lost trial (C losses, D losses, shared overlap, and unique losses), extracts:
  - benchmark, item_key, task_id, baseline/edited pass, score, tokens, stop_reason
  - baseline & edited loop status (exact-repeat period/onset, #115 cheap strict)
  - baseline answer vs edited answer (extracted + rendered tail after </think>)
  - detailed behavior classification:
      * edited_runaway_loop (edited model entered a new loop)
      * edited_length_stop_no_loop (ran out of budget / rambling truncation)
      * edited_early_stop_or_short (stopped much shorter than baseline, <0.5x tokens)
      * edited_dropped_content_or_incomplete (missing required constraints / rows / format)
      * edited_clean_wrong_reasoning (finished cleanly with full answer, reached different wrong conclusion)
      * extraction_or_delimiter_artifact (#110 check!)
  - systematic pattern flags:
      * involves_long_context_gt2048 (prompt or response > 2,048 tokens)
      * involves_copying_or_exact_transcription (prompt asks to copy/format/constrain exact words/grids/lists)
      * involves_arc_grid
      * involves_ifbench_constraint (with exact failed constraint names from grading detail!)
  - prompt preview + baseline final answer + edited final answer + short reasoning diff excerpt.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import (
    SCORED_OUTCOMES,
    benchmark_scores,
    logical_samples,
    terminal_attempts,
)
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item1_audit_0CD import _cheap_115_strict, _extract_gpqa_letter, _extract_stored_grading, _split_reasoning_and_content
from loop_onset import detect_strict_loop
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer, reconstruct_tokens

RECORDS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1"
OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/regression_audit_0CD.json"
BENCHMARKS = ("genomeqa", "arc-agi-2", "ifbench", "gpqa-diamond")
ARMS = ("arm0-baseline", "armC-brake-boost", "armD-pushpull-L46")


def _prompt_text(sample: dict[str, Any]) -> str:
    pt = str(sample.get("prompt_text") or "")
    if not pt and sample.get("prompt_messages"):
        pt = "\n".join(str(m.get("content") or "") for m in sample["prompt_messages"])
    return pt


def _extract_ifbench_failures(sample: dict[str, Any]) -> list[str]:
    grading = sample.get("grading")
    if not isinstance(grading, dict):
        return []
    out: list[str] = []
    det = grading.get("detail") or grading.get("details") or grading
    if isinstance(det, dict):
        for k, v in det.items():
            if isinstance(v, bool) and not v:
                out.append(str(k))
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, dict) and item.get("passed") is False:
                        out.append(str(item.get("instruction") or item.get("constraint") or item.get("name") or item)[:100])
    return out


def _classify_loss(r0: dict[str, Any], re_row: dict[str, Any]) -> tuple[str, list[str]]:
    """Classify WHY the edited model lost a baseline-correct, non-repeating item."""
    flags: list[str] = []
    p_low = r0["prompt_head"].lower()
    if r0["prompt_tokens"] >= 2048 or r0["n_tokens"] >= 2048:
        flags.append("context_or_trace_gt2048")
    if r0["bench"] == "arc-agi-2":
        flags.append("arc_grid")
    if r0["bench"] == "ifbench":
        flags.append("instruction_constraint")
    if any(w in p_low for w in ("exact", "verbatim", "copy", "repeat", "exactly", "table", "grid", "list all", "include the exact", "keyword", "format")):
        flags.append("copy_or_format_sensitive")

    if re_row["merged_boundary_110"] or re_row["gpqa_extraction_mismatch"]:
        return "extraction_or_delimiter_artifact", flags
    if re_row["runaway_strict"]:
        return "edited_new_runaway_loop", flags
    if re_row["is_length_stop"]:
        return "edited_length_stop_truncation", flags
    if re_row["empty_final_content"]:
        return "edited_empty_final_content", flags
    ratio = re_row["n_tokens"] / max(1, r0["n_tokens"])
    if ratio < 0.50:
        flags.append(f"much_shorter({ratio:.2f}x)")
        return "edited_early_stop_or_short", flags
    if re_row["bench"] == "ifbench":
        return "edited_ifbench_constraint_miss", flags
    if re_row["has_exact_repeat"]:
        flags.append("edited_nonrunaway_repeat")
    return "edited_clean_wrong_answer", flags


def _scan_arm_rich(arm: str, tok: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for bench in BENCHMARKS:
        run_id = f"loopinterp-{arm}-{bench}"
        run_dir = f"{RECORDS_PREFIX}/{run_id}"
        rec = read_record(f"{run_dir}/record.json")
        reader = ReadView(rec.results_path or f"{run_dir}/results")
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
        cap = 65536 if bench == "genomeqa" else 131072
        items: dict[str, Any] = {}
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
            if not resp_text and resp_ids:
                resp_text = tok.decode(resp_ids, skip_special_tokens=False)
            comp_tok = attempt.get("completion_tokens")
            n_tok = int(comp_tok) if comp_tok is not None else len(resp_ids)
            fr = str(attempt.get("stop_reason") or sample.get("finish_reason") or "unknown")
            is_len = (fr == "length") or (n_tok >= cap - 64)
            cheap = _cheap_115_strict(resp_text)
            m = detect_strict_loop(resp_ids)
            p_entry = primary_trials.get(k)
            score_f = float(p_entry[0]) if p_entry is not None else 0.0
            passed = score_f >= 0.5
            rc = _split_reasoning_and_content(resp_text, raw_obj)
            stored_ext, gold_ans = _extract_stored_grading(sample)
            indep_gpqa = _extract_gpqa_letter(rc["final_text"]) if bench == "gpqa-diamond" else None
            gpqa_mismatch = False
            if bench == "gpqa-diamond" and gold_ans is not None and indep_gpqa is not None:
                gl = re.sub(r"[^A-D]", "", gold_ans.upper())[:1]
                if gl and (indep_gpqa == gl) != passed:
                    gpqa_mismatch = True

            pt = _prompt_text(sample)
            ik = f"{dataset}|{source_row}|{trial_num}"
            items[ik] = {
                "bench": bench,
                "item_key": ik,
                "task_id": str(attempt["task_id"]),
                "score": score_f,
                "passed": passed,
                "has_exact_repeat": m is not None,
                "runaway_strict": bool(m is not None and (is_len or cheap)),
                "period": int(m.period) if m is not None else None,
                "onset_resp": int(m.onset_resp) if m is not None else None,
                "stop_reason": fr,
                "is_length_stop": is_len,
                "prompt_tokens": len(prompt_ids),
                "n_tokens": n_tok,
                "merged_boundary_110": rc["merged_boundary_110"],
                "empty_final_content": rc["empty_final_content"],
                "gpqa_extraction_mismatch": gpqa_mismatch,
                "stored_extracted": stored_ext[:200] if stored_ext else None,
                "gold_answer": gold_ans[:200] if gold_ans else None,
                "indep_gpqa_letter": indep_gpqa,
                "final_text": rc["final_text"][:500],
                "final_tail": rc["final_text"][-300:],
                "prompt_head": pt[:450],
                "ifbench_failures": _extract_ifbench_failures(sample) if bench == "ifbench" else [],
                "grading_raw_preview": json.dumps(sample.get("grading"))[:350] if sample.get("grading") else None,
            }
        out[bench] = items
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-s3", default=OUT_S3)
    args = parser.parse_args()

    t0 = time.monotonic()
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/reg_tok"))
    data = {arm: _scan_arm_rich(arm, tok) for arm in ARMS}

    c_losses_all: list[dict[str, Any]] = []
    d_losses_all: list[dict[str, Any]] = []
    c_losses_nonrep: list[dict[str, Any]] = []
    d_losses_nonrep: list[dict[str, Any]] = []

    for bench in BENCHMARKS:
        keys = sorted(set(data["arm0-baseline"][bench]) & set(data["armC-brake-boost"][bench]) & set(data["armD-pushpull-L46"][bench]))
        for k in keys:
            r0 = data["arm0-baseline"][bench][k]
            rc = data["armC-brake-boost"][bench][k]
            rd = data["armD-pushpull-L46"][bench][k]
            if not r0["passed"]:
                continue
            base_nonrep = not r0["has_exact_repeat"]
            for arm_label, re_row, lst_all, lst_nr in (
                ("C", rc, c_losses_all, c_losses_nonrep),
                ("D", rd, d_losses_all, d_losses_nonrep),
            ):
                if re_row["passed"]:
                    continue
                cat, flags = _classify_loss(r0, re_row)
                other_passed = rd["passed"] if arm_label == "C" else rc["passed"]
                rec = {
                    "arm": arm_label,
                    "bench": bench,
                    "item_key": k,
                    "task_id": r0["task_id"],
                    "baseline_non_repeating": base_nonrep,
                    "shared_loss_both_C_and_D": not other_passed,
                    "loss_category": cat,
                    "systematic_flags": flags,
                    "prompt_tokens": r0["prompt_tokens"],
                    "arm0_tokens": r0["n_tokens"],
                    "arm0_score": r0["score"],
                    "edited_tokens": re_row["n_tokens"],
                    "edited_score": re_row["score"],
                    "edited_stop_reason": re_row["stop_reason"],
                    "edited_has_exact_repeat": re_row["has_exact_repeat"],
                    "edited_runaway_strict": re_row["runaway_strict"],
                    "edited_period": re_row["period"],
                    "edited_onset": re_row["onset_resp"],
                    "merged_boundary_110": re_row["merged_boundary_110"],
                    "gpqa_extraction_mismatch": re_row["gpqa_extraction_mismatch"],
                    "gold_answer": r0["gold_answer"],
                    "arm0_extracted": r0["stored_extracted"] or r0["indep_gpqa_letter"],
                    "edited_extracted": re_row["stored_extracted"] or re_row["indep_gpqa_letter"],
                    "arm0_final_preview": r0["final_text"][:260],
                    "edited_final_preview": re_row["final_text"][:260],
                    "ifbench_failures_edited": re_row["ifbench_failures"],
                    "grading_preview_edited": re_row["grading_raw_preview"],
                    "prompt_preview": r0["prompt_head"][:300],
                }
                lst_all.append(rec)
                if base_nonrep:
                    lst_nr.append(rec)

    c_keys = {r["item_key"] for r in c_losses_all}
    d_keys = {r["item_key"] for r in d_losses_all}
    c_nr_keys = {r["item_key"] for r in c_losses_nonrep}
    d_nr_keys = {r["item_key"] for r in d_losses_nonrep}

    def _summarize(lst: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(lst),
            "by_bench": dict(Counter(r["bench"] for r in lst)),
            "by_category": dict(Counter(r["loss_category"] for r in lst)),
            "by_flag": dict(Counter(f for r in lst for f in r["systematic_flags"])),
            "extraction_artifacts_110": sum(1 for r in lst if r["merged_boundary_110"] or r["gpqa_extraction_mismatch"]),
        }

    report = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "all_baseline_pass_losses": {
            "C_count": len(c_losses_all),
            "D_count": len(d_losses_all),
            "shared_both_C_and_D": len(c_keys & d_keys),
            "unique_to_C": len(c_keys - d_keys),
            "unique_to_D": len(d_keys - c_keys),
            "C_summary": _summarize(c_losses_all),
            "D_summary": _summarize(d_losses_all),
        },
        "baseline_pass_non_repeating_losses": {
            "C_count": len(c_losses_nonrep),
            "D_count": len(d_losses_nonrep),
            "shared_both_C_and_D": len(c_nr_keys & d_nr_keys),
            "unique_to_C": len(c_nr_keys - d_nr_keys),
            "unique_to_D": len(d_nr_keys - c_nr_keys),
            "C_summary": _summarize(c_losses_nonrep),
            "D_summary": _summarize(d_losses_nonrep),
        },
        "C_losses_items": c_losses_all,
        "D_losses_items": d_losses_all,
    }

    ofs, op = fs_factory.url_to_fs(args.out_s3)
    raw = json.dumps(report, indent=2).encode("utf-8")
    with ofs.open(op, "wb") as f:
        f.write(raw)
    print(f"Wrote {args.out_s3} ({len(raw)} bytes)", flush=True)
    print("REGRESSION_AUDIT_BEGIN")
    print(raw.decode("utf-8"))
    print("REGRESSION_AUDIT_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
