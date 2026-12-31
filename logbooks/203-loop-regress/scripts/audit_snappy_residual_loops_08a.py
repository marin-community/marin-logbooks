#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Zero-GPU in-region cw-us-east-08a forensic census & seeded 100-item sample of Snappy residual _cheap_115_strict flags.

Reads the exact 23 Pass-36 Marin Mochi Snappy (posgate128) run dirs on cw-us-east-08a,
collects a full census of every _cheap_115_strict-flagged response (length stop rate,
graded-correct rate, exact sub-criterion, token onset relative to pos_gate=[128,256],
and family breakdown), and draws a reproducible seeded (seed=20261231) stratified sample
of 100 flagged responses with onset & tail excerpts for manual labeling and 20-item
Cold Reader verification.
"""

from __future__ import annotations

import gc
import json
import math
import random
import sys
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.rollout_results import SCORED_OUTCOMES, benchmark_scores, logical_samples, terminal_attempts
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_mxfp8_23fam import BENCH_CAPS, _extract_fields_notok
from loop_onset import detect_strict_loop

OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/snappy_residual_loops_census.json"
SEED = 20261231
SAMPLE_N = 100


def _cheap_115_diagnostics(text: str) -> dict[str, Any]:
    """Exact same logic as audit_arms._cheap_115_strict, returning detailed diagnostics & onset word index."""
    raw_bytes = text.encode("utf-8", errors="replace")
    words = text.lower().split()
    n_words = len(words)

    zlib_ratio: float | None = None
    hit_zlib = False
    if len(raw_bytes) >= 2048:
        tail = raw_bytes[-8192:]
        zlib_ratio = round(len(zlib.compress(tail, level=6)) / len(tail), 4)
        if zlib_ratio < 0.12:
            hit_zlib = True

    n = 8
    uniq8_ratio: float | None = None
    hit_uniq8 = False
    hit_consec = False
    max_consec = 0
    best_per: int | None = None
    best_onset_word: int | None = None
    first_rep8_word: int | None = None

    if n_words >= n:
        total_grams = n_words - n + 1
        seen: set[tuple[str, ...]] = set()
        last_pos: dict[tuple[str, ...], int] = {}
        active: dict[int, tuple[int, int, int]] = {}  # per -> (last_i, streak, start_i)
        pstart = max(0, n_words - 12_000)
        for i in range(total_grams):
            g = tuple(words[i : i + n])
            if g in seen and first_rep8_word is None:
                first_rep8_word = i
            seen.add(g)
            if i >= pstart:
                prev = last_pos.get(g)
                last_pos[g] = i
                if prev is not None:
                    per = i - prev
                    if 1 <= per <= 512:
                        pi, st, s_i = active.get(per, (-2, 0, i))
                        if pi == i - 1:
                            st += 1
                        else:
                            st = 1
                            s_i = prev
                        active[per] = (i, st, s_i)
                        if st >= 3 * per:
                            rw = st + n - 1 + per
                            if rw > max_consec:
                                max_consec = rw
                                best_per = per
                                best_onset_word = s_i
        uniq8_ratio = round(len(seen) / total_grams, 4)
        if n_words >= 64 and uniq8_ratio < 0.45:
            hit_uniq8 = True
        if max_consec >= 120:
            hit_consec = True

    # Also find earliest word index where an 8-gram repeats >= 4 times (useful onset proxy when zlib/uniq8 hit)
    earliest_4x_word: int | None = None
    if n_words >= n:
        counts: Counter[tuple[str, ...]] = Counter()
        first_seen: dict[tuple[str, ...], int] = {}
        for i in range(n_words - n + 1):
            g = tuple(words[i : i + n])
            if g not in first_seen:
                first_seen[g] = i
            counts[g] += 1
            if counts[g] == 4:
                earliest_4x_word = first_seen[g]
                break

    flagged = hit_zlib or hit_uniq8 or hit_consec
    return {
        "flagged": flagged,
        "hit_zlib": hit_zlib,
        "hit_uniq8": hit_uniq8,
        "hit_consec": hit_consec,
        "zlib_ratio": zlib_ratio,
        "uniq8_ratio": uniq8_ratio,
        "max_consec_words": max_consec,
        "consec_period_words": best_per,
        "consec_onset_word": best_onset_word,
        "earliest_4x_word": earliest_4x_word,
        "n_words": n_words,
        "n_chars": len(text),
    }


def _onset_excerpt(text: str, onset_word: int | None, n_words: int) -> str:
    if not text:
        return ""
    if onset_word is None or n_words <= 0:
        return text[:450]
    frac = max(0.0, min(1.0, onset_word / max(1, n_words)))
    approx_char = int(frac * len(text))
    lo = max(0, approx_char - 120)
    hi = min(len(text), approx_char + 480)
    return text[lo:hi]


def _scan_family(fam: str, run_dir: str, category: str) -> dict[str, Any]:
    cap = BENCH_CAPS.get(fam, 131072)
    results_path = f"{run_dir.rstrip('/')}/results"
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

    n_scored = 0
    flagged_items: list[dict[str, Any]] = []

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
        n_tok = int(comp_tok) if comp_tok is not None else len(tf["resp_ids"])
        fr = str(attempt.get("stop_reason") or sample.get("finish_reason") or "unknown")
        is_len = (fr == "length") or (tf["n_turns"] == 1 and n_tok >= cap - 64)

        p_entry = primary_trials.get(k)
        score_f = float(p_entry[0]) if p_entry is not None else 0.0
        passed = score_f >= 0.5
        n_scored += 1

        diag = _cheap_115_diagnostics(resp_text)
        if not diag["flagged"]:
            continue

        # Also check exact token-ID strict loop onset (detect_strict_loop) across turns
        best_tok_m = None
        for tr_ids in tf["turn_resp_ids"]:
            m_t = detect_strict_loop(tr_ids)
            if m_t is not None and (best_tok_m is None or m_t.run_len > best_tok_m.run_len):
                best_tok_m = m_t

        # Approximate token onset from word onset when exact token IDs unavailable
        ref_word = diag["consec_onset_word"] if diag["consec_onset_word"] is not None else diag["earliest_4x_word"]
        approx_onset_tok: int | None = None
        if best_tok_m is not None and best_tok_m.onset_resp is not None:
            approx_onset_tok = int(best_tok_m.onset_resp)
        elif ref_word is not None and diag["n_words"] > 0 and n_tok > 0:
            approx_onset_tok = int(round((ref_word / diag["n_words"]) * n_tok))

        # Gate bucket relative to pos_gate = [128, 256] (NOTE: pos_gate uses FULL KV position = prompt_tokens + resp_pos,
        # AND we also report response-relative token onset!)
        prompt_tok = int(attempt.get("prompt_tokens") or len(tf["prompt_ids"]) or 0)
        abs_onset_pos = (prompt_tok + approx_onset_tok) if (approx_onset_tok is not None and prompt_tok > 0) else None

        flagged_items.append(
            {
                "family": fam,
                "category": category,
                "item_key": f"{dataset}|{source_row}|{trial_num}",
                "score": round(score_f, 4),
                "passed": passed,
                "stop_reason": fr,
                "is_length_stop": is_len,
                "n_turns": tf["n_turns"],
                "prompt_tokens": prompt_tok,
                "completion_tokens": n_tok,
                "cap": cap,
                "has_end_think": tf["has_end_think"],
                "empty_final": tf["empty_final_content"],
                "exact_tok_loop_hit": best_tok_m is not None,
                "exact_tok_onset": int(best_tok_m.onset_resp) if best_tok_m is not None else None,
                "exact_tok_period": int(best_tok_m.period) if best_tok_m is not None else None,
                "exact_tok_run_len": int(best_tok_m.run_len) if best_tok_m is not None else None,
                "approx_resp_onset_tok": approx_onset_tok,
                "abs_kv_onset_pos": abs_onset_pos,
                "diag": diag,
                # Keep excerpts compact for inspection
                "head_excerpt": resp_text[:320],
                "onset_excerpt": _onset_excerpt(resp_text, ref_word, diag["n_words"]),
                "tail_excerpt": resp_text[-750:] if len(resp_text) > 750 else resp_text,
            }
        )

    del blobs, samples_by_key, attempts
    gc.collect()
    return {
        "family": fam,
        "category": category,
        "n_scored": n_scored,
        "n_flagged": len(flagged_items),
        "flagged_rate": round(len(flagged_items) / max(1, n_scored), 5),
        "n_flagged_length_stop": sum(1 for x in flagged_items if x["is_length_stop"]),
        "n_flagged_correct": sum(1 for x in flagged_items if x["passed"]),
        "n_flagged_exact_tok_loop": sum(1 for x in flagged_items if x["exact_tok_loop_hit"]),
        "n_onset_resp_lt128": sum(1 for x in flagged_items if x["approx_resp_onset_tok"] is not None and x["approx_resp_onset_tok"] < 128),
        "n_onset_resp_128_255": sum(1 for x in flagged_items if x["approx_resp_onset_tok"] is not None and 128 <= x["approx_resp_onset_tok"] < 256),
        "n_onset_resp_ge256": sum(1 for x in flagged_items if x["approx_resp_onset_tok"] is not None and x["approx_resp_onset_tok"] >= 256),
        "n_onset_abs_lt128": sum(1 for x in flagged_items if x["abs_kv_onset_pos"] is not None and x["abs_kv_onset_pos"] < 128),
        "n_onset_abs_128_255": sum(1 for x in flagged_items if x["abs_kv_onset_pos"] is not None and 128 <= x["abs_kv_onset_pos"] < 256),
        "n_onset_abs_ge256": sum(1 for x in flagged_items if x["abs_kv_onset_pos"] is not None and x["abs_kv_onset_pos"] >= 256),
        "flagged_items": flagged_items,
    }


def _draw_stratified_sample(all_by_fam: dict[str, list[dict[str, Any]]], target_n: int, seed: int) -> list[dict[str, Any]]:
    """Draw a reproducible seeded stratified sample of ~100 flagged responses across all flagged families.

    Allocates at least 2 items (or all available if <=2) to every non-empty family so rare families
    are represented, and distributes the remaining slots proportionally to each family's flagged count.
    """
    rng = random.Random(seed)
    non_empty = {f: list(items) for f, items in sorted(all_by_fam.items()) if items}
    for f in non_empty:
        rng.shuffle(non_empty[f])

    alloc: dict[str, int] = {}
    for f, items in non_empty.items():
        alloc[f] = min(2, len(items))

    rem = target_n - sum(alloc.values())
    if rem > 0:
        # Proportional to remaining pool size
        rem_pool = {f: len(items) - alloc[f] for f, items in non_empty.items()}
        tot_rem = sum(rem_pool.values())
        if tot_rem > 0:
            fracs = {}
            for f, cap_r in rem_pool.items():
                add = int(math.floor(rem * cap_r / tot_rem))
                add = min(add, cap_r)
                alloc[f] += add
                fracs[f] = (rem * cap_r / tot_rem) - add
            still = target_n - sum(alloc.values())
            for f in sorted(fracs, key=lambda k: fracs[k], reverse=True):
                if still <= 0:
                    break
                if alloc[f] < len(non_empty[f]):
                    alloc[f] += 1
                    still -= 1

    sample: list[dict[str, Any]] = []
    idx = 1
    for f in sorted(non_empty):
        k = alloc[f]
        n_fam = len(non_empty[f])
        for it in non_empty[f][:k]:
            rec = dict(it)
            rec["sample_id"] = idx
            rec["stratum_n_flagged"] = n_fam
            rec["stratum_n_sampled"] = k
            rec["sample_weight"] = round(n_fam / max(1, k), 4)
            sample.append(rec)
            idx += 1
    return sample


def main() -> int:
    t0 = time.time()
    p36 = json.loads(Path("logbooks/203-loop-regress/evidence/posgate128_pass36.json").read_text())

    census_fams: dict[str, Any] = {}
    all_flagged_by_fam: dict[str, list[dict[str, Any]]] = {}

    for fam in sorted(p36["families"]):
        fd = p36["families"][fam]
        res = _scan_family(fam, fd["edit_run_dir"], fd["category"])
        all_flagged_by_fam[fam] = res.pop("flagged_items")
        census_fams[fam] = res
        print(
            f"  {fam:24s} ({res['category']:5s}) | flagged={res['n_flagged']:4d}/{res['n_scored']:4d} ({res['flagged_rate']*100:5.1f}%) "
            f"| len_stop={res['n_flagged_length_stop']:4d} | correct={res['n_flagged_correct']:4d} "
            f"| resp<128={res['n_onset_resp_lt128']} 128-255={res['n_onset_resp_128_255']} >=256={res['n_onset_resp_ge256']}",
            flush=True,
        )

    sample100 = _draw_stratified_sample(all_flagged_by_fam, SAMPLE_N, SEED)

    # Also aggregate population totals (all 23 & chat-17)
    def _pop_totals(cat_filter: str | None) -> dict[str, Any]:
        sub = [v for v in census_fams.values() if cat_filter is None or v["category"] == cat_filter]
        nf = sum(v["n_flagged"] for v in sub)
        ns = sum(v["n_scored"] for v in sub)
        return {
            "n_families": len(sub),
            "n_scored_total": ns,
            "n_flagged_total": nf,
            "pooled_flagged_rate": round(nf / max(1, ns), 5),
            "eq_weight_flagged_rate": round(sum(v["flagged_rate"] for v in sub) / len(sub), 5),
            "n_flagged_length_stop": sum(v["n_flagged_length_stop"] for v in sub),
            "flagged_length_stop_share": round(sum(v["n_flagged_length_stop"] for v in sub) / max(1, nf), 5),
            "n_flagged_correct": sum(v["n_flagged_correct"] for v in sub),
            "flagged_correct_share": round(sum(v["n_flagged_correct"] for v in sub) / max(1, nf), 5),
            "n_flagged_exact_tok_loop": sum(v["n_flagged_exact_tok_loop"] for v in sub),
            "n_onset_resp_lt128": sum(v["n_onset_resp_lt128"] for v in sub),
            "n_onset_resp_128_255": sum(v["n_onset_resp_128_255"] for v in sub),
            "n_onset_resp_ge256": sum(v["n_onset_resp_ge256"] for v in sub),
            "n_onset_abs_lt128": sum(v["n_onset_abs_lt128"] for v in sub),
            "n_onset_abs_128_255": sum(v["n_onset_abs_128_255"] for v in sub),
            "n_onset_abs_ge256": sum(v["n_onset_abs_ge256"] for v in sub),
        }

    out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "seed": SEED,
        "sample_n": len(sample100),
        "totals_all23": _pop_totals(None),
        "totals_chat17": _pop_totals("chat"),
        "totals_agent6": _pop_totals("agent"),
        "families": census_fams,
        "sample100": sample100,
    }

    fs_out, out_p = fs_factory.url_to_fs(OUT_S3)
    with fs_out.open(out_p, "wb") as f:
        f.write(json.dumps(out, separators=(",", ":")).encode("utf-8"))

    print("RESIDUAL_CENSUS_BEGIN", flush=True)
    print(json.dumps(out, separators=(",", ":")), flush=True)
    print("RESIDUAL_CENSUS_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
