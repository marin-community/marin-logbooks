# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Item 1 (DIRECTIVE-1229-1000 / #208 §6.1): Zero-compute 0 / C / D trial-by-trial audit.

Reads the archived #198 FineStore evaluation outputs for:
  - arm0-baseline (0)
  - armC-brake-boost (C, 3-head)
  - armD-pushpull-L46 (D, 6-head)
across genomeqa, arc-agi-2, ifbench, gpqa-diamond (560 paired trials).

Produces:
  1. Full trial-by-trial join: scores, exact-repeat flag, first-repeat position, period,
     escape-after-repeat, tokens-after-first-repeat, stop reason, final/extracted answer,
     and output token counts across 0 / C / D.
  2. Exact 2x2x2 (0, C, D) pass/fail contingency table, paired C vs D McNemar p-values,
     and counts of wins unique to C (C=1, D=0) vs unique to D (D=1, C=0).
  3. Independent #110 answer-extraction check against rendered output text across all
     1,680 trials (checking reasoning-delimiter merges, missing delimiters, and
     rendered-answer vs grader-verdict disagreements).
  4. Audit of the 5 sampled passing Arm D GPQA-Diamond R9+G1 judge items (and Arm 0
     passing GPQA items) that drove the wide rambling CI in the baseline judge pilot.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import zlib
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
from loop_onset import detect_strict_loop
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer, reconstruct_tokens

RECORDS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1"
JUDGE_PILOT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/judge/r9_arm0_armD_core4.json"
OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/item1_audit_0CD.json"
BENCHMARKS = ("genomeqa", "arc-agi-2", "ifbench", "gpqa-diamond")
ARMS = ("arm0-baseline", "armC-brake-boost", "armD-pushpull-L46")


def _mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact two-sided binomial p-value for p=0.5
    total = 0.0
    for i in range(k + 1):
        total += math.comb(n, i) * (0.5**n)
    return min(1.0, 2.0 * total)


def _cheap_115_strict(text: str) -> bool:
    raw_bytes = text.encode("utf-8", errors="replace")
    words = text.lower().split()
    n_words = len(words)
    if len(raw_bytes) >= 2048:
        tail = raw_bytes[-8192:]
        if len(zlib.compress(tail, level=6)) / len(tail) < 0.12:
            return True
    n = 8
    if n_words >= n:
        total_grams = n_words - n + 1
        seen: set[tuple[str, ...]] = set()
        last_pos: dict[tuple[str, ...], int] = {}
        active: dict[int, tuple[int, int]] = {}
        pstart = max(0, n_words - 12_000)
        max_consec = 0
        for i in range(total_grams):
            g = tuple(words[i : i + n])
            seen.add(g)
            if i >= pstart:
                prev = last_pos.get(g)
                last_pos[g] = i
                if prev is not None:
                    per = i - prev
                    if 1 <= per <= 512:
                        pi, st = active.get(per, (-2, 0))
                        st = st + 1 if pi == i - 1 else 1
                        active[per] = (i, st)
                        if st >= 3 * per:
                            rw = st + n - 1 + per
                            if rw > max_consec:
                                max_consec = rw
        if (n_words >= 64 and len(seen) / total_grams < 0.45) or max_consec >= 120:
            return True
    return False


def _split_reasoning_and_content(resp_text: str, raw_obj: dict[str, Any] | None) -> dict[str, Any]:
    """Inspect reasoning vs final content and check for #110 delimiter-merge artifacts."""
    # Check raw_obj structured fields first (vLLM grug reasoning_parser)
    msg_content = None
    msg_reasoning = None
    if isinstance(raw_obj, dict):
        # Try common FineStore blob shapes
        for candidate in (
            raw_obj,
            raw_obj.get("response") if isinstance(raw_obj.get("response"), dict) else None,
            raw_obj.get("output") if isinstance(raw_obj.get("output"), dict) else None,
        ):
            if not isinstance(candidate, dict):
                continue
            if "content" in candidate and isinstance(candidate["content"], str):
                msg_content = candidate["content"]
            if "reasoning_content" in candidate and isinstance(candidate["reasoning_content"], str):
                msg_reasoning = candidate["reasoning_content"]
            choices = candidate.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                msg = choices[0].get("message")
                if isinstance(msg, dict):
                    if isinstance(msg.get("content"), str):
                        msg_content = msg["content"]
                    if isinstance(msg.get("reasoning_content"), str):
                        msg_reasoning = msg["reasoning_content"]
                    elif isinstance(msg.get("reasoning"), str):
                        msg_reasoning = msg["reasoning"]

    # Check raw rendered text for think delimiters
    delim_matches = list(re.finditer(r"(</think>|</thought>|<\|end_of_thought\|>|<\|/thought\|>)", resp_text))
    has_close_delim = bool(delim_matches)
    merged_boundary = False
    boundary_ctx = ""
    rendered_after_delim = resp_text
    if delim_matches:
        m = delim_matches[-1]
        pre = resp_text[max(0, m.start() - 20) : m.start()]
        post = resp_text[m.end() : m.end() + 40]
        rendered_after_delim = resp_text[m.end() :]
        boundary_ctx = f"{pre!r} | {m.group(0)} | {post!r}"
        # #110 check: if stripping the delimiter merges two alphanumeric/word tokens with no whitespace
        if pre and post and pre[-1].isalnum() and post[0].isalnum():
            merged_boundary = True
    elif msg_content is not None:
        rendered_after_delim = msg_content

    # Also check if reasoning exists but final content is empty (closed or unclosed thinking)
    empty_final_content = not (rendered_after_delim or "").strip()
    return {
        "has_close_delim": has_close_delim,
        "merged_boundary_110": merged_boundary,
        "boundary_ctx": boundary_ctx[:160],
        "empty_final_content": empty_final_content,
        "has_msg_content": msg_content is not None,
        "has_msg_reasoning": msg_reasoning is not None,
        "final_text": (msg_content if msg_content is not None else rendered_after_delim).strip(),
        "rendered_after_delim": rendered_after_delim.strip(),
    }


def _extract_gpqa_letter(text: str) -> str | None:
    """Independent MCQ letter extractor on rendered final text for GPQA-Diamond audit."""
    if not text:
        return None
    # Common official GPQA / Mochi answer formats (ordered strongest -> weakest)
    patterns = [
        r"(?i)ANSWER\s*:\s*\(?([A-D])\)?\b",
        r"(?i)final\s+answer\s*(?:is|:)\s*\*?\*?\(?([A-D])\)?\*?\*?\b",
        r"\\boxed\{\s*(?:\\text\{)?\(?([A-D])\)?\}?\s*\}",
        r"(?i)the\s+correct\s+(?:answer|option|choice)\s+is\s*\*?\*?\(?([A-D])\)?\*?\*?\b",
        r"(?m)^\s*\*?\*?\(?([A-D])\)?\*?\*?\.?\s*$",
    ]
    for pat in patterns:
        ms = list(re.finditer(pat, text))
        if ms:
            return ms[-1].group(1).upper()
    return None


def _extract_stored_grading(sample: dict[str, Any]) -> tuple[str | None, str | None]:
    """Pull (extracted_answer, gold_answer) from sample grading/doc metadata if present."""
    extracted = None
    gold = None
    if sample.get("target_text"):
        gold = str(sample["target_text"]).strip()
    grading = sample.get("grading")
    if isinstance(grading, dict):
        for k in ("extracted", "extracted_answer", "prediction", "predicted", "answer"):
            if grading.get(k) is not None:
                extracted = str(grading[k]).strip()
                break
        for k in ("expected", "target", "reference", "gold"):
            if grading.get(k) is not None and gold is None:
                gold = str(grading[k]).strip()
                break
        det = grading.get("detail")
        if isinstance(det, dict):
            if extracted is None:
                for k in ("extracted", "extracted_answer", "prediction", "answer"):
                    if det.get(k) is not None:
                        extracted = str(det[k]).strip()
                        break
            if gold is None:
                for k in ("expected", "target", "reference", "gold"):
                    if det.get(k) is not None:
                        gold = str(det[k]).strip()
                        break
    doc_raw = sample.get("doc")
    if gold is None and isinstance(doc_raw, str) and doc_raw.strip():
        try:
            doc = json.loads(doc_raw)
        except Exception:
            doc = {}
        if isinstance(doc, dict):
            for k in ("answer", "target", "expected", "gold", "correct_letter"):
                if doc.get(k) is not None:
                    gold = str(doc[k]).strip()
                    break
    return extracted, gold


def _scan_arm(arm: str, tokenizer: Any) -> dict[str, dict[str, Any]]:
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
        samples_by_key = {(row["trial_id"], row["doc_id"]): row for row in logical_samples(reader)}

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
            trial_id_str = f"{dataset}/{trial_num}/{attempt['retry']}"
            sample = samples_by_key.get((trial_id_str, attempt["task_id"]))
            if sample is None:
                continue
            raw_obj = None
            bname = attempt.get("result_blob")
            if bname and bname in blobs:
                try:
                    raw_obj = json.loads(blobs[bname])
                except Exception:
                    raw_obj = None

            _, resp_ids, _, resp_text = reconstruct_tokens(tokenizer, sample, raw_obj)
            if not resp_text and resp_ids:
                resp_text = tokenizer.decode(resp_ids, skip_special_tokens=False)
            comp_tok = attempt.get("completion_tokens")
            n_tok = int(comp_tok) if comp_tok is not None else len(resp_ids)
            fr = str(attempt.get("stop_reason") or sample.get("finish_reason") or "unknown")
            is_length_stop = (fr == "length") or (n_tok >= cap - 64)
            cheap_115 = _cheap_115_strict(resp_text)
            match = detect_strict_loop(resp_ids)
            p_entry = primary_trials.get(k)
            score_f = float(p_entry[0]) if p_entry is not None else 0.0
            passed = score_f >= 0.5

            has_exact = match is not None
            runaway = bool(has_exact and (is_length_stop or cheap_115))
            onset_resp = int(match.onset_resp) if match is not None else None
            period = int(match.period) if match is not None else None
            toks_after_onset = (n_tok - onset_resp) if onset_resp is not None else 0
            escaped_after_repeat = bool(has_exact and not is_length_stop)

            rc = _split_reasoning_and_content(resp_text, raw_obj)
            stored_ext, gold_ans = _extract_stored_grading(sample)
            indep_gpqa = _extract_gpqa_letter(rc["final_text"]) if bench == "gpqa-diamond" else None
            indep_gpqa_full = _extract_gpqa_letter(resp_text[-2000:]) if bench == "gpqa-diamond" else None

            # Check potential answer-extraction anomaly
            gpqa_mismatch = False
            if bench == "gpqa-diamond" and gold_ans is not None:
                gold_clean = re.sub(r"[^A-D]", "", gold_ans.upper())[:1]
                if gold_clean and indep_gpqa is not None:
                    indep_pass = indep_gpqa == gold_clean
                    if indep_pass != passed:
                        gpqa_mismatch = True

            # Check if merged delimiter sits next to answer text
            item_key = f"{dataset}|{source_row}|{trial_num}"
            items[item_key] = {
                "bench": bench,
                "item_key": item_key,
                "task_id": str(attempt["task_id"]),
                "score": score_f,
                "passed": passed,
                "has_exact_repeat": has_exact,
                "runaway_strict": runaway,
                "cheap_115_strict": cheap_115,
                "onset_resp": onset_resp,
                "period": period,
                "tokens_after_onset": toks_after_onset,
                "escaped_after_repeat": escaped_after_repeat,
                "stop_reason": fr,
                "is_length_stop": is_length_stop,
                "n_tokens": n_tok,
                "has_close_delim": rc["has_close_delim"],
                "merged_boundary_110": rc["merged_boundary_110"],
                "boundary_ctx": rc["boundary_ctx"],
                "empty_final_content": rc["empty_final_content"],
                "stored_extracted": stored_ext[:120] if stored_ext else None,
                "gold_answer": gold_ans[:120] if gold_ans else None,
                "indep_gpqa_letter": indep_gpqa,
                "indep_gpqa_full_tail": indep_gpqa_full,
                "gpqa_extraction_mismatch": gpqa_mismatch,
                "final_tail": rc["final_text"][-220:],
            }
        out[bench] = items
        print(f"[item1] scanned {arm}/{bench}: n={len(items)}", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-s3", default=OUT_S3)
    args = parser.parse_args()

    t0 = time.monotonic()
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/mochi_tok"))
    data = {arm: _scan_arm(arm, tok) for arm in ARMS}

    # 1. Per-arm summary + paired 0 / C / D comparison
    per_arm_summary: dict[str, Any] = {}
    for arm in ARMS:
        bench_stats = {}
        for bench in BENCHMARKS:
            rows = list(data[arm][bench].values())
            n = len(rows)
            toks = [r["n_tokens"] for r in rows]
            rep_rows = [r for r in rows if r["has_exact_repeat"]]
            onsets = [r["onset_resp"] for r in rep_rows if r["onset_resp"] is not None]
            after_rep = [r["tokens_after_onset"] for r in rep_rows]
            bench_stats[bench] = {
                "n": n,
                "primary_score": round(float(np.mean([r["score"] for r in rows])), 5),
                "pass_count": sum(1 for r in rows if r["passed"]),
                "exact_repeat_count": len(rep_rows),
                "exact_repeat_rate": round(len(rep_rows) / max(1, n), 5),
                "runaway_strict_count": sum(1 for r in rows if r["runaway_strict"]),
                "runaway_strict_rate": round(sum(1 for r in rows if r["runaway_strict"]) / max(1, n), 5),
                "length_stop_count": sum(1 for r in rows if r["is_length_stop"]),
                "length_stop_rate": round(sum(1 for r in rows if r["is_length_stop"]) / max(1, n), 5),
                "escaped_after_repeat_count": sum(1 for r in rep_rows if r["escaped_after_repeat"]),
                "escaped_and_passed_count": sum(1 for r in rep_rows if r["escaped_after_repeat"] and r["passed"]),
                "total_tokens": int(sum(toks)),
                "mean_tokens": round(float(np.mean(toks)), 1),
                "median_tokens": round(float(np.median(toks)), 1),
                "median_onset_resp": round(float(np.median(onsets)), 1) if onsets else None,
                "mean_tokens_after_onset": round(float(np.mean(after_rep)), 1) if after_rep else None,
            }
        per_arm_summary[arm] = {
            "macro_primary": round(float(np.mean([bench_stats[b]["primary_score"] for b in BENCHMARKS])), 5),
            "macro_runaway_strict": round(float(np.mean([bench_stats[b]["runaway_strict_rate"] for b in BENCHMARKS])), 5),
            "macro_length_stop": round(float(np.mean([bench_stats[b]["length_stop_rate"] for b in BENCHMARKS])), 5),
            "total_tokens_all_560": int(sum(bench_stats[b]["total_tokens"] for b in BENCHMARKS)),
            "per_benchmark": bench_stats,
        }

    base_toks = per_arm_summary["arm0-baseline"]["total_tokens_all_560"]
    for arm in ARMS:
        t_tot = per_arm_summary[arm]["total_tokens_all_560"]
        per_arm_summary[arm]["token_delta_vs_arm0_pct"] = round(100.0 * (t_tot - base_toks) / max(1, base_toks), 2)

    # 2. Exact trial-by-trial 0 / C / D join
    contingency_all = Counter()
    contingency_by_bench: dict[str, Counter] = defaultdict(Counter)
    c_unique_wins: list[dict[str, Any]] = []
    d_unique_wins: list[dict[str, Any]] = []
    cd_paired_by_bench: dict[str, dict[str, Any]] = {}
    c_vs_0_by_bench: dict[str, dict[str, Any]] = {}
    d_vs_0_by_bench: dict[str, dict[str, Any]] = {}

    for bench in BENCHMARKS:
        keys = sorted(
            set(data["arm0-baseline"][bench])
            & set(data["armC-brake-boost"][bench])
            & set(data["armD-pushpull-L46"][bench])
        )
        c_only_n = d_only_n = both_pass_n = both_fail_n = 0
        c_w0 = c_l0 = d_w0 = d_l0 = 0
        c_only_reasons = Counter()
        d_only_reasons = Counter()
        for k in keys:
            r0 = data["arm0-baseline"][bench][k]
            rc = data["armC-brake-boost"][bench][k]
            rd = data["armD-pushpull-L46"][bench][k]
            p0, pc, pd = int(r0["passed"]), int(rc["passed"]), int(rd["passed"])
            tag = f"0={p0},C={pc},D={pd}"
            contingency_all[tag] += 1
            contingency_by_bench[bench][tag] += 1

            if pc and not p0:
                c_w0 += 1
            elif p0 and not pc:
                c_l0 += 1
            if pd and not p0:
                d_w0 += 1
            elif p0 and not pd:
                d_l0 += 1

            if pc and not pd:
                c_only_n += 1
                why = (
                    "D_runaway_loop"
                    if rd["runaway_strict"]
                    else ("D_length_stop" if rd["is_length_stop"] else "D_clean_wrong")
                )
                c_only_reasons[(why, "0_looped" if r0["runaway_strict"] else "0_clean")] += 1
                c_unique_wins.append(
                    {
                        "bench": bench,
                        "item_key": k,
                        "why_D_lost": why,
                        "arm0_passed": r0["passed"],
                        "arm0_runaway": r0["runaway_strict"],
                        "arm0_period": r0["period"],
                        "armC_tokens": rc["n_tokens"],
                        "armC_stop": rc["stop_reason"],
                        "armD_tokens": rd["n_tokens"],
                        "armD_stop": rd["stop_reason"],
                        "armD_period": rd["period"],
                        "armD_onset": rd["onset_resp"],
                    }
                )
            elif pd and not pc:
                d_only_n += 1
                why = (
                    "C_runaway_loop"
                    if rc["runaway_strict"]
                    else ("C_length_stop" if rc["is_length_stop"] else "C_clean_wrong")
                )
                d_only_reasons[(why, "0_looped" if r0["runaway_strict"] else "0_clean")] += 1
                d_unique_wins.append(
                    {
                        "bench": bench,
                        "item_key": k,
                        "why_C_lost": why,
                        "arm0_passed": r0["passed"],
                        "arm0_runaway": r0["runaway_strict"],
                        "arm0_period": r0["period"],
                        "armC_tokens": rc["n_tokens"],
                        "armC_stop": rc["stop_reason"],
                        "armC_period": rc["period"],
                        "armC_onset": rc["onset_resp"],
                        "armD_tokens": rd["n_tokens"],
                        "armD_stop": rd["stop_reason"],
                    }
                )
            elif pc and pd:
                both_pass_n += 1
            else:
                both_fail_n += 1

        cd_paired_by_bench[bench] = {
            "n_paired": len(keys),
            "both_pass": both_pass_n,
            "both_fail": both_fail_n,
            "unique_to_C": c_only_n,
            "unique_to_D": d_only_n,
            "net_D_minus_C": d_only_n - c_only_n,
            "mcnemar_p_D_vs_C": round(_mcnemar_exact_p(d_only_n, c_only_n), 5),
            "why_D_lost_on_C_unique": {f"{a}|{b}": v for (a, b), v in c_only_reasons.items()},
            "why_C_lost_on_D_unique": {f"{a}|{b}": v for (a, b), v in d_only_reasons.items()},
        }
        c_vs_0_by_bench[bench] = {
            "C_wins_over_0": c_w0,
            "C_losses_vs_0": c_l0,
            "net": c_w0 - c_l0,
            "mcnemar_p": round(_mcnemar_exact_p(c_w0, c_l0), 6),
        }
        d_vs_0_by_bench[bench] = {
            "D_wins_over_0": d_w0,
            "D_losses_vs_0": d_l0,
            "net": d_w0 - d_l0,
            "mcnemar_p": round(_mcnemar_exact_p(d_w0, d_l0), 6),
        }

    tot_c_only = len(c_unique_wins)
    tot_d_only = len(d_unique_wins)

    # 3. #110 Answer-extraction audit across all 1,680 trials
    extraction_audit: dict[str, Any] = {}
    for arm in ARMS:
        merged_110 = []
        empty_final_non_len = []
        gpqa_mismatches = []
        gpqa_checked = 0
        gpqa_unparsed_non_len = []
        for bench in BENCHMARKS:
            for r in data[arm][bench].values():
                if r["merged_boundary_110"]:
                    merged_110.append({"bench": bench, "item_key": r["item_key"], "passed": r["passed"], "ctx": r["boundary_ctx"]})
                if r["empty_final_content"] and not r["is_length_stop"]:
                    empty_final_non_len.append({"bench": bench, "item_key": r["item_key"], "passed": r["passed"], "stop": r["stop_reason"], "n_tok": r["n_tokens"]})
                if bench == "gpqa-diamond":
                    if r["indep_gpqa_letter"] is not None:
                        gpqa_checked += 1
                    elif not r["is_length_stop"]:
                        gpqa_unparsed_non_len.append({"item_key": r["item_key"], "passed": r["passed"], "gold": r["gold_answer"], "stored": r["stored_extracted"], "tail": r["final_tail"]})
                    if r["gpqa_extraction_mismatch"]:
                        gpqa_mismatches.append(
                            {
                                "item_key": r["item_key"],
                                "passed": r["passed"],
                                "gold": r["gold_answer"],
                                "stored_extracted": r["stored_extracted"],
                                "indep_gpqa_letter": r["indep_gpqa_letter"],
                                "indep_gpqa_full_tail": r["indep_gpqa_full_tail"],
                                "stop": r["stop_reason"],
                                "tail": r["final_tail"],
                            }
                        )
        extraction_audit[arm] = {
            "total_trials": sum(len(data[arm][b]) for b in BENCHMARKS),
            "merged_boundary_110_count": len(merged_110),
            "merged_boundary_110_examples": merged_110[:10],
            "empty_final_non_length_stop_count": len(empty_final_non_len),
            "empty_final_non_length_stop_examples": empty_final_non_len[:10],
            "gpqa_indep_parsed_count": gpqa_checked,
            "gpqa_unparsed_non_len_count": len(gpqa_unparsed_non_len),
            "gpqa_unparsed_non_len_examples": gpqa_unparsed_non_len[:10],
            "gpqa_extraction_mismatch_count": len(gpqa_mismatches),
            "gpqa_extraction_mismatches": gpqa_mismatches,
        }

    # 4. Audit the passing GPQA-Diamond items from the R9+G1 baseline judge pilot
    gpqa_judge_audit: dict[str, Any] = {}
    try:
        jfs, jp = fs_factory.url_to_fs(JUDGE_PILOT_S3)
        with jfs.open(jp, "rb") as f:
            jdata = json.loads(f.read().decode("utf-8"))
        vp = jp.replace(".json", "_verdicts.jsonl")
        verdicts: list[dict[str, Any]] = []
        if jfs.exists(vp):
            with jfs.open(vp, "rb") as f:
                verdicts = [json.loads(line) for line in f.read().decode("utf-8").splitlines() if line.strip()]
        for arm_j in ("arm0-baseline", "armD-pushpull-L46"):
            gp = jdata.get("arms", {}).get(arm_j, {}).get("per_benchmark", {}).get("gpqa-diamond", {})
            passed_items = [
                v for v in verdicts
                if v.get("arm") == arm_j and v.get("benchmark") == "gpqa-diamond" and v.get("stratum") == "passed"
            ]
            enriched = []
            for d in passed_items:
                tid = str(d.get("task_id") or "")
                ik = str(d.get("item_key") or d.get("key") or "")
                matched = None
                for k, row in data[arm_j]["gpqa-diamond"].items():
                    if (ik and k == ik) or (tid and row["task_id"] == tid):
                        matched = row
                        break
                enriched.append(
                    {
                        "item_key": ik or (matched["item_key"] if matched else ""),
                        "final_label": d.get("final_label"),
                        "pass1_flag": d.get("pass1_flag"),
                        "subtype_rationale": d.get("subtype_rationale") or d.get("rationale") or d.get("pass1_rationale"),
                        "n_tokens": matched["n_tokens"] if matched else d.get("n_tokens"),
                        "has_exact_repeat": matched["has_exact_repeat"] if matched else None,
                        "stop_reason": matched["stop_reason"] if matched else None,
                    }
                )
            gpqa_judge_audit[arm_j] = {
                "pop_counts": gp.get("pop_counts"),
                "rambling_rate": gp.get("rambling_rate"),
                "rambling_ci95": gp.get("rambling_ci95"),
                "n_passed_judged": len(passed_items),
                "passed_label_counts": dict(Counter(d.get("final_label") for d in passed_items)),
                "passed_items": enriched,
            }
    except Exception as e:
        gpqa_judge_audit["error"] = str(e)

    report = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "per_arm_summary": per_arm_summary,
        "contingency_all_560": dict(sorted(contingency_all.items())),
        "contingency_by_bench": {b: dict(sorted(contingency_by_bench[b].items())) for b in BENCHMARKS},
        "paired_C_vs_D_overall": {
            "n_paired": sum(cd_paired_by_bench[b]["n_paired"] for b in BENCHMARKS),
            "unique_to_C": tot_c_only,
            "unique_to_D": tot_d_only,
            "net_D_minus_C": tot_d_only - tot_c_only,
            "mcnemar_p_D_vs_C": round(_mcnemar_exact_p(tot_d_only, tot_c_only), 5),
        },
        "paired_C_vs_D_by_bench": cd_paired_by_bench,
        "paired_C_vs_0_by_bench": c_vs_0_by_bench,
        "paired_D_vs_0_by_bench": d_vs_0_by_bench,
        "c_unique_wins": c_unique_wins,
        "d_unique_wins": d_unique_wins,
        "extraction_audit_110": extraction_audit,
        "gpqa_passing_judge_audit": gpqa_judge_audit,
    }

    ofs, op = fs_factory.url_to_fs(args.out_s3)
    raw_bytes = json.dumps(report, indent=2).encode("utf-8")
    with ofs.open(op, "wb") as f:
        f.write(raw_bytes)
    print(f"Wrote {args.out_s3} ({len(raw_bytes)} bytes)", flush=True)

    # Print compact stdout summary for local capture
    compact = {k: v for k, v in report.items() if k not in ("c_unique_wins", "d_unique_wins")}
    compact["c_unique_wins_count"] = len(c_unique_wins)
    compact["d_unique_wins_count"] = len(d_unique_wins)
    compact["c_unique_wins_sample"] = c_unique_wins[:15]
    compact["d_unique_wins_sample"] = d_unique_wins[:15]
    print("ITEM1_REPORT_BEGIN")
    print(json.dumps(compact, indent=2))
    print("ITEM1_REPORT_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
