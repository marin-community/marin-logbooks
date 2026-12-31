# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Manifest-driven deep regression forensics engine for #203 (loop-regress).

Reads sealed FineStore evaluation outputs for baseline vs. edited Mochi SFT2 arms
and produces:
  1. Per-family paired metrics with question-clustered paired bootstrap 95% CIs
     (reproducing exact primary_trials weights), McNemar p-values, 3-way loop rates
     (#198 exact-period, SkyRL suffix, Jais 4-copy char, #115 cheap strict), length
     stops, coverage, and token counts.
  2. Exhaustive item-by-item lost-answer forensics (every baseline-passed trial lost
     by an edited arm, tracking both all and baseline-non-repeating subsets), with:
       - Fully parsed nested grading.detail (gold/expected, stored extracted, IFBench
         per-type strict & loose metrics, ARC grid cell diffs, PDBThink schema/cluster)
       - Strict post-</think> #110 extraction & delimiter-merge audit
       - 3-way loop diagnostics on every loss (especially non-strict length stops)
       - Format-only near-miss detection (dropped FINAL:, 3-letter AA codes, markdown
         fences with loose=1.0)
       - Untruncated prompt/answer/reasoning-tail previews for manual verification
  3. Multi-arm overlap analysis (e.g. C vs D shared vs unique losses).
  4. Base-rate Fisher exact enrichment tests for systematic failure patterns
     (prompt >= 2048, trace >= 2048, ARC grids, copy/format sensitivity, IFBench
     subtypes, PDBThink answer schemas).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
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
from detectors_3way import detect_jais_4copy_char, detect_skyrl_suffix
from loop_onset import detect_strict_loop
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer

AA3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


def _mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_n_fact = math.lgamma(n + 1)
    log_half_n = -n * math.log(2.0)
    log_terms = [
        log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(k + 1)
    ]
    m = max(log_terms)
    total = math.exp(m) * sum(math.exp(t - m) for t in log_terms)
    return min(1.0, 2.0 * total)


def _fisher_exact_2x2(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p-value for 2x2 table [[a, b], [c, d]]."""
    n = a + b + c + d
    if n == 0:
        return 1.0
    r1 = a + b
    r2 = c + d
    c1 = a + c
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    denom = math.comb(n, c1)
    if denom == 0:
        return 1.0

    def _prob(x: int) -> float:
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / denom

    p_obs = _prob(a)
    return min(1.0, sum(_prob(x) for x in range(lo, hi + 1) if _prob(x) <= p_obs + 1e-12))


def _paired_cluster_bootstrap(
    cluster_rows: list[tuple[float, float, float]],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap over question clusters.

    Each element of `cluster_rows` is `(sum_base_weighted, sum_edit_weighted, sum_weight)`
    for one question cluster.
    """
    m = len(cluster_rows)
    if m == 0:
        return {"base": 0.0, "edit": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    arr = np.asarray(cluster_rows, dtype=np.float64)
    tot_w = float(arr[:, 2].sum())
    if tot_w <= 0:
        return {"base": 0.0, "edit": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    base_pt = float(arr[:, 0].sum() / tot_w)
    edit_pt = float(arr[:, 1].sum() / tot_w)
    delta_pt = edit_pt - base_pt
    if m == 1:
        return {
            "base": round(base_pt, 5),
            "edit": round(edit_pt, 5),
            "delta": round(delta_pt, 5),
            "ci_lo": round(delta_pt, 5),
            "ci_hi": round(delta_pt, 5),
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    sampled = arr[idx]  # (n_boot, m, 3)
    w_sum = sampled[:, :, 2].sum(axis=1)
    valid = w_sum > 0
    deltas = (sampled[valid, :, 1].sum(axis=1) - sampled[valid, :, 0].sum(axis=1)) / w_sum[valid]
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "base": round(base_pt, 5),
        "edit": round(edit_pt, 5),
        "delta": round(delta_pt, 5),
        "ci_lo": round(float(lo), 5),
        "ci_hi": round(float(hi), 5),
    }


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


def _prompt_text(sample: dict[str, Any]) -> str:
    pt = str(sample.get("prompt_text") or "")
    if not pt and sample.get("prompt_messages"):
        pt = "\n".join(str(m.get("content") or "") for m in sample["prompt_messages"])
    return pt


def _extract_turn_fields(
    tok: Any,
    sample: dict[str, Any],
    raw_obj: dict[str, Any] | None,
) -> dict[str, Any]:
    """Extract prompt_ids, per-turn and concatenated response_ids, reasoning, and final content."""
    prompt_ids: list[int] = []
    all_resp_ids: list[int] = []
    turn_resp_ids: list[list[int]] = []
    last_reasoning = ""
    last_content = ""
    all_resp_text_parts: list[str] = []
    n_turns = 0
    has_structured_msg = False

    if isinstance(raw_obj, dict):
        convs = raw_obj.get("conversations") or []
        if convs:
            conv = convs[-1]
            steps = conv.get("steps") or []
            if steps:
                n_turns = len(steps)
                for idx_s, step in enumerate(steps):
                    turn = (step or {}).get("turn") or {}
                    if idx_s == 0:
                        prompt_ids = list(turn.get("prompt_token_ids") or conv.get("prompt_token_ids") or [])
                    r_ids = list(turn.get("response_token_ids") or [])
                    if r_ids:
                        turn_resp_ids.append(r_ids)
                        all_resp_ids.extend(r_ids)
                    raw_msg = (turn.get("metadata") or {}).get("evaluation_raw_message") or turn.get("message") or {}
                    if isinstance(raw_msg, dict) and ("content" in raw_msg or "reasoning_content" in raw_msg or "reasoning" in raw_msg):
                        has_structured_msg = True
                        r_txt = str(raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or "")
                        c_txt = str(raw_msg.get("content") or "")
                        last_reasoning = r_txt
                        last_content = c_txt
                        if r_txt and c_txt:
                            all_resp_text_parts.append(f"<think>\n{r_txt}\n</think>\n{c_txt}")
                        elif r_txt:
                            all_resp_text_parts.append(f"<think>\n{r_txt}")
                        elif c_txt:
                            all_resp_text_parts.append(c_txt)
            if not prompt_ids:
                prompt_ids = list(conv.get("prompt_token_ids") or [])
            if not all_resp_ids:
                r_ids = list(conv.get("response_token_ids") or [])
                if r_ids:
                    all_resp_ids = r_ids
                    turn_resp_ids = [r_ids]

    if not prompt_ids:
        pt = _prompt_text(sample)
        if pt:
            prompt_ids = [int(t) for t in tok(pt, add_special_tokens=True)["input_ids"]]

    raw_decoded = tok.decode(all_resp_ids, skip_special_tokens=False) if all_resp_ids else ""
    resp_text = "\n".join(all_resp_text_parts) if all_resp_text_parts else str(sample.get("output") or raw_decoded)
    if not all_resp_ids and resp_text:
        all_resp_ids = [int(t) for t in tok(resp_text, add_special_tokens=False)["input_ids"]]
        turn_resp_ids = [all_resp_ids]

    # Check #110 delimiter boundary on BOTH raw_decoded (exact token stream) and resp_text
    delim_source = raw_decoded if raw_decoded else resp_text
    delim_matches = list(re.finditer(r"(</think>|</thought>|<\|end_of_thought\|>|<\|/thought\|>)", delim_source))
    has_close_delim = bool(delim_matches)
    merged_boundary_110 = False
    boundary_ctx = ""
    if delim_matches:
        m = delim_matches[-1]
        pre = delim_source[max(0, m.start() - 20) : m.start()]
        post = delim_source[m.end() : m.end() + 40]
        boundary_ctx = f"{pre!r} | {m.group(0)} | {post!r}"
        if pre and post and pre[-1].isalnum() and post[0].isalnum():
            merged_boundary_110 = True

    # Determine strict post-</think> final_text (NEVER falling back into unclosed <think>!)
    if has_structured_msg:
        final_text = last_content.strip()
        reasoning_text = last_reasoning.strip()
        has_end_think = has_close_delim or bool(final_text)
    else:
        tm = list(re.finditer(r"(</think>|</thought>|<\|end_of_thought\|>|<\|/thought\|>)", resp_text))
        if tm:
            has_end_think = True
            reasoning_text = resp_text[: tm[-1].start()].replace("<think>", "").strip()
            final_text = resp_text[tm[-1].end() :].strip()
        elif resp_text.lstrip().startswith("<think>"):
            has_end_think = False
            reasoning_text = resp_text.lstrip()[len("<think>") :].strip()
            final_text = ""
        else:
            has_end_think = True
            reasoning_text = ""
            final_text = resp_text.strip()

    return {
        "prompt_ids": prompt_ids,
        "resp_ids": all_resp_ids,
        "turn_resp_ids": turn_resp_ids,
        "n_turns": max(1, n_turns),
        "resp_text": resp_text,
        "reasoning_text": reasoning_text,
        "final_text": final_text,
        "has_end_think": has_end_think,
        "merged_boundary_110": merged_boundary_110,
        "boundary_ctx": boundary_ctx[:160],
        "empty_final_content": not bool(final_text),
    }


def _parse_grading(sample: dict[str, Any]) -> dict[str, Any]:
    """Recursively parse sample['grading'] including JSON-encoded detail strings."""
    g = sample.get("grading")
    if not isinstance(g, dict):
        return {}
    det = g.get("detail")
    if isinstance(det, str):
        try:
            det = json.loads(det)
        except Exception:
            det = {"raw_str": det}
    inner = det.get("detail") if isinstance(det, dict) and isinstance(det.get("detail"), dict) else (det if isinstance(det, dict) else {})
    if isinstance(inner, str):
        try:
            inner = json.loads(inner)
        except Exception:
            inner = {}

    metrics = inner.get("metrics") if isinstance(inner.get("metrics"), dict) else {}
    strict_per_type = {
        k.replace("strict_per_type:", ""): float(v)
        for k, v in metrics.items()
        if k.startswith("strict_per_type:")
    }
    loose_per_type = {
        k.replace("loose_per_type:", ""): float(v)
        for k, v in metrics.items()
        if k.startswith("loose_per_type:")
    }

    expected = None
    extracted = None
    for src in (inner, det if isinstance(det, dict) else {}, sample):
        if expected is None:
            for k in ("expected", "gold", "gold_answer", "target", "reference"):
                if src.get(k) is not None and str(src.get(k)).strip() != "":
                    expected = str(src.get(k))
                    break
        if extracted is None:
            for k in ("extracted", "predicted", "prediction", "parsed_answer"):
                if src.get(k) is not None:
                    extracted = str(src.get(k))
                    break

    gp = inner.get("genomeqa_parsing") if isinstance(inner.get("genomeqa_parsing"), dict) else None
    if gp:
        if extracted is None and gp.get("answer") is not None:
            extracted = str(gp.get("answer"))
        if expected is None:
            for k in ("expected", "gold", "label", "target"):
                if gp.get(k) is not None:
                    expected = str(gp.get(k))
                    break

    pdb_row = inner.get("pdbthink_row") if isinstance(inner.get("pdbthink_row"), dict) else None

    return {
        "status": det.get("status") if isinstance(det, dict) else None,
        "error": str(det.get("error"))[:500] if isinstance(det, dict) and det.get("error") is not None else None,
        "reason": inner.get("reason") if isinstance(inner, dict) else None,
        "expected": expected[:300] if expected else None,
        "stored_extracted": extracted[:300] if extracted is not None else None,
        "metrics": metrics,
        "strict_per_type": strict_per_type,
        "loose_per_type": loose_per_type,
        "strict_prompt_accuracy": metrics.get("strict_prompt_accuracy"),
        "loose_prompt_accuracy": metrics.get("loose_prompt_accuracy"),
        "genomeqa_parsing": gp,
        "pdbthink_row": pdb_row,
    }


def _extract_gpqa_letter_post_think(final_text: str) -> str | None:
    if not final_text:
        return None
    patterns = [
        r"\\boxed\{\s*(?:\\text\{)?\(?([A-D])\)?\}?\s*\}",
        r"(?i)ANSWER\s*:\s*\(?([A-D])\)?\b",
        r"(?i)final\s+answer\s*(?:is|:)\s*\*?\*?\(?([A-D])\)?\*?\*?\b",
        r"(?i)the\s+correct\s+(?:answer|option|choice)\s+is\s*\*?\*?\(?([A-D])\)?\*?\*?\b",
        r"(?m)^\s*\*?\*?\(?([A-D])\)?\*?\*?\.?\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, final_text)
        if matches:
            return matches[-1].upper()
    return None


def _parse_arc_grid(text: str) -> list[list[int]] | None:
    if not text:
        return None
    # Search for last valid 2D list of ints
    candidates = re.findall(r"\[\s*\[[\d,\s\[\]\n]+\]\s*\]", text)
    for cand in reversed(candidates):
        try:
            obj = ast.literal_eval(cand)
            if (
                isinstance(obj, list)
                and obj
                and all(isinstance(row, list) and row and all(isinstance(x, int) for x in row) for row in obj)
            ):
                return obj
        except Exception:
            continue
    return None


def _arc_grid_diff(gold_text: str, pred_text: str) -> dict[str, Any] | None:
    g = _parse_arc_grid(gold_text)
    p = _parse_arc_grid(pred_text)
    if g is None and p is None:
        return None
    res: dict[str, Any] = {
        "gold_shape": [len(g), len(g[0])] if g else None,
        "pred_shape": [len(p), len(p[0])] if p else None,
    }
    if g and p:
        g_rows, g_cols = len(g), len(g[0])
        p_rows, p_cols = len(p), len(p[0])
        res["same_shape"] = (g_rows == p_rows) and (g_cols == p_cols)
        if res["same_shape"]:
            matches = sum(1 for r in range(g_rows) for c in range(g_cols) if g[r][c] == p[r][c])
            total = g_rows * g_cols
            res["cell_accuracy"] = round(matches / max(1, total), 4)
            res["n_wrong_cells"] = total - matches
        # Check if predicted grid collapsed to identical repeated rows
        uniq_rows = len({tuple(r) for r in p})
        res["pred_unique_rows"] = uniq_rows
        res["gold_unique_rows"] = len({tuple(r) for r in g})
    return res


def _normalize_pdb_answer(text: str) -> tuple[str, bool, bool]:
    """Return (normalized_core, had_final_prefix, had_3letter_aa)."""
    m = re.search(r"(?i)FINAL\s*:\s*(.+)", text)
    had_final = m is not None
    core = m.group(1).strip() if m else text.strip().splitlines()[-1].strip() if text.strip() else ""
    had_3letter = False

    def _repl(match: re.Match[str]) -> str:
        nonlocal had_3letter
        chain, aa3, num = match.group(1), match.group(2).upper(), match.group(3)
        if aa3 in AA3_TO_1:
            had_3letter = True
            return f"{chain}:{AA3_TO_1[aa3]}{num}"
        return match.group(0)

    norm = re.sub(r"\b([A-Za-z0-9]):([A-Za-z]{3})(\d+)\b", _repl, core)
    norm = re.sub(r"\s+", " ", norm).strip().rstrip(".")
    return norm, had_final, had_3letter


def _detect_format_near_miss(bench: str, r0: dict[str, Any], re_row: dict[str, Any]) -> str | None:
    """Detect cases where the edited model produced the right core answer but missed format/wrapper."""
    if re_row["is_length_stop"] or re_row["empty_final_content"]:
        return None
    if bench == "ifbench":
        g = re_row["grading_parsed"]
        if g.get("strict_prompt_accuracy") == 0.0 and g.get("loose_prompt_accuracy") == 1.0:
            return "ifbench_loose_pass_strict_fail_wrapper"
    if bench == "pdbthink":
        ref_txt = str(r0.get("final_text") or (re_row.get("grading_parsed") or {}).get("expected") or "")
        n0, _, _ = _normalize_pdb_answer(ref_txt)
        ne, had_final, had_3aa = _normalize_pdb_answer(str(re_row.get("final_text") or ""))
        if n0 and ne and n0.lower() == ne.lower():
            reasons = []
            if not had_final:
                reasons.append("dropped_FINAL_prefix")
            if had_3aa:
                reasons.append("3letter_aa_code_instead_of_1letter")
            if reasons:
                return "+".join(reasons)
    return None


def _classify_loss(bench: str, r0: dict[str, Any], re_row: dict[str, Any]) -> tuple[str, list[str], str | None]:
    flags: list[str] = []
    p_low = r0["prompt_text"].lower()
    if r0["prompt_tokens"] >= 2048:
        flags.append("prompt_ge_2048")
    if r0["n_tokens"] >= 2048:
        flags.append("baseline_trace_ge_2048")
    if bench == "arc-agi-2":
        flags.append("arc_grid")
    if bench == "ifbench":
        flags.append("instruction_constraint")
    if any(
        w in p_low
        for w in (
            "exact",
            "verbatim",
            "copy",
            "repeat",
            "exactly",
            "table",
            "grid",
            "list all",
            "include the exact",
            "keyword",
            "format",
            "only output this sentence",
            "create stairs",
        )
    ):
        flags.append("copy_or_format_sensitive")

    near_miss = _detect_format_near_miss(bench, r0, re_row)
    if near_miss:
        flags.append(f"format_near_miss:{near_miss}")

    if re_row["merged_boundary_110"] or re_row["gpqa_extraction_mismatch"]:
        return "extraction_or_delimiter_artifact", flags, near_miss
    sr_low = str(re_row.get("stop_reason") or "").lower()
    if sr_low == "total_tool_time":
        return "edited_tool_timeout", flags, near_miss
    if "timeout" in sr_low:
        return "edited_turn_timeout", flags, near_miss
    if re_row["runaway_strict"]:
        return "edited_new_runaway_loop", flags, near_miss
    if re_row["is_length_stop"]:
        if re_row["detectors"]["jais_4copy_char"]["hit"] or re_row["detectors"]["skyrl_suffix_4"]["hit"]:
            flags.append("length_stop_with_near_loop")
        return "edited_length_stop_truncation", flags, near_miss
    if re_row["empty_final_content"]:
        return "edited_empty_final_content", flags, near_miss
    if near_miss:
        return "edited_format_wrapper_or_schema_miss", flags, near_miss
    ratio = re_row["n_tokens"] / max(1, r0["n_tokens"])
    if r0["n_tokens"] >= 500 and ratio < 0.50:
        flags.append(f"much_shorter({ratio:.2f}x)")
        return "edited_early_stop_or_short", flags, near_miss
    if bench == "ifbench":
        return "edited_ifbench_constraint_miss", flags, near_miss
    if re_row["has_exact_repeat"]:
        flags.append("edited_nonrunaway_repeat")
    return "edited_clean_wrong_answer", flags, near_miss


def _scan_run(tok: Any, run_dir: str, bench: str, cap: int) -> dict[str, Any]:
    run_dir = run_dir.rstrip("/")
    results_path = f"{run_dir}/results"
    fs_r, rec_p = fs_factory.url_to_fs(f"{run_dir}/record.json")
    if fs_r.exists(rec_p):
        try:
            rec = read_record(f"{run_dir}/record.json")
            if rec.results_path:
                results_path = rec.results_path
        except Exception:
            pass
    reader = ReadView(results_path)
    attempts = terminal_attempts(reader)
    scores_map = benchmark_scores(reader, include_trials=True)
    if not scores_map:
        return {
            "bench": bench,
            "run_dir": run_dir,
            "primary_metric": "unknown",
            "primary_score_recorded": 0.0,
            "n_total": len(attempts),
            "n_scored": 0,
            "n_infra_error": len(attempts),
            "items": {},
        }
    _, bench_score = max(scores_map.items(), key=lambda kv: kv[1].coverage.n_scored)
    primary_metric = str(bench_score.protocol.primary_metric)
    primary_score_recorded = float(bench_score.metrics.get(primary_metric, 0.0))
    primary_trials = bench_score.primary_trials or {}
    samples_by_key = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}

    n_total = len(attempts)
    scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]
    n_infra = sum(1 for a in attempts.values() if a.get("outcome") not in SCORED_OUTCOMES)

    blob_names = [attempts[k]["result_blob"] for k in scored_keys if attempts[k].get("result_blob")]
    blobs: dict[str, bytes] = {}
    for i in range(0, len(blob_names), 256):
        try:
            blobs.update(reader.read_blobs(blob_names[i : i + 256]))
        except Exception:
            pass

    items: dict[str, dict[str, Any]] = {}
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

        tf = _extract_turn_fields(tok, sample, raw_obj)
        resp_ids = tf["resp_ids"]
        resp_text = tf["resp_text"]
        comp_tok = attempt.get("completion_tokens")
        n_tok = int(comp_tok) if comp_tok is not None else len(resp_ids)
        fr = str(attempt.get("stop_reason") or sample.get("finish_reason") or "unknown")
        is_len = (fr == "length") or (tf["n_turns"] == 1 and n_tok >= cap - 64)

        # Run 3-way loop detectors across turns (for multi-turn, take strongest hit)
        best_m = None
        best_sky8 = detect_skyrl_suffix([], minimum_occurrences=8)
        best_sky4 = detect_skyrl_suffix([], minimum_occurrences=4)
        for tr_ids in tf["turn_resp_ids"]:
            m_t = detect_strict_loop(tr_ids)
            if m_t is not None and (best_m is None or m_t.run_len > best_m.run_len):
                best_m = m_t
            s8 = detect_skyrl_suffix(tr_ids, minimum_occurrences=8)
            if s8.hit and not best_sky8.hit:
                best_sky8 = s8
            s4 = detect_skyrl_suffix(tr_ids, minimum_occurrences=4)
            if s4.hit and not best_sky4.hit:
                best_sky4 = s4
        jais = detect_jais_4copy_char(resp_text)
        cheap = _cheap_115_strict(resp_text)

        p_entry = primary_trials.get(k)
        score_f = float(p_entry[0]) if p_entry is not None else 0.0
        weight_f = float(p_entry[1]) if (p_entry is not None and len(p_entry) > 1) else 1.0
        passed = score_f >= 0.5

        gp = _parse_grading(sample)
        indep_gpqa = _extract_gpqa_letter_post_think(tf["final_text"]) if bench == "gpqa-diamond" else None
        gpqa_mismatch = False
        if bench == "gpqa-diamond" and gp.get("expected") and tf["has_end_think"] and not is_len:
            gl = re.sub(r"[^A-D]", "", str(gp["expected"]).upper())[:1]
            if gl and indep_gpqa is not None and (indep_gpqa == gl) != passed:
                gpqa_mismatch = True

        ik = f"{dataset}|{source_row}|{trial_num}"
        cluster_key = f"{dataset}|{source_row}"
        items[ik] = {
            "bench": bench,
            "item_key": ik,
            "cluster_key": cluster_key,
            "task_id": str(attempt["task_id"]),
            "score": score_f,
            "weight": weight_f,
            "passed": passed,
            "n_turns": tf["n_turns"],
            "has_exact_repeat": best_m is not None,
            "runaway_strict": bool(best_m is not None and (is_len or cheap)),
            "cheap_115": cheap,
            "period": int(best_m.period) if best_m is not None else None,
            "onset_resp": int(best_m.onset_resp) if best_m is not None else None,
            "detectors": {
                "exact_198": {
                    "hit": best_m is not None,
                    "onset": int(best_m.onset_resp) if best_m is not None else None,
                    "period": int(best_m.period) if best_m is not None else None,
                    "copies": int(best_m.run_len // max(1, best_m.period)) if best_m is not None else None,
                },
                "skyrl_suffix_8": {
                    "hit": best_sky8.hit,
                    "onset": best_sky8.onset,
                    "period": best_sky8.period,
                    "copies": best_sky8.copies,
                },
                "skyrl_suffix_4": {
                    "hit": best_sky4.hit,
                    "onset": best_sky4.onset,
                    "period": best_sky4.period,
                    "copies": best_sky4.copies,
                },
                "jais_4copy_char": {
                    "hit": jais.hit,
                    "onset": jais.onset,
                    "period": jais.period,
                    "copies": jais.copies,
                },
            },
            "stop_reason": fr,
            "is_length_stop": is_len,
            "prompt_tokens": len(tf["prompt_ids"]),
            "n_tokens": n_tok,
            "has_end_think": tf["has_end_think"],
            "merged_boundary_110": tf["merged_boundary_110"],
            "boundary_ctx": tf["boundary_ctx"],
            "empty_final_content": tf["empty_final_content"],
            "gpqa_extraction_mismatch": gpqa_mismatch,
            "indep_gpqa_post_think": indep_gpqa,
            "prompt_text": _prompt_text(sample),
            "final_text": tf["final_text"],
            "reasoning_tail": tf["reasoning_text"][-800:],
            "grading_parsed": gp,
        }

    return {
        "run_dir": run_dir,
        "primary_metric": primary_metric,
        "primary_score_recorded": round(primary_score_recorded, 5),
        "n_total": n_total,
        "n_scored": len(scored_keys),
        "n_infra_error": n_infra,
        "items": items,
    }


def _enrichment_table(
    base_passed_rows: list[tuple[dict[str, Any], dict[str, Any], bool]],
) -> dict[str, Any]:
    """Compute base rate vs loss rate + Fisher exact p across baseline-passed items.

    Each tuple is `(r0, re_row, is_loss)`.
    """

    def _test(predicate: Any) -> dict[str, Any]:
        # [[feat_loss, feat_keep], [nofeat_loss, nofeat_keep]]
        fl = fk = nl = nk = 0
        for r0, re_row, is_loss in base_passed_rows:
            if predicate(r0, re_row):
                if is_loss:
                    fl += 1
                else:
                    fk += 1
            else:
                if is_loss:
                    nl += 1
                else:
                    nk += 1
        return {
            "feat_n": fl + fk,
            "feat_losses": fl,
            "feat_loss_rate": round(fl / max(1, fl + fk), 4),
            "nofeat_n": nl + nk,
            "nofeat_losses": nl,
            "nofeat_loss_rate": round(nl / max(1, nl + nk), 4),
            "fisher_p": round(_fisher_exact_2x2(fl, fk, nl, nk), 5),
        }

    copy_words = (
        "exact",
        "verbatim",
        "copy",
        "repeat",
        "exactly",
        "table",
        "grid",
        "list all",
        "include the exact",
        "keyword",
        "format",
        "only output this sentence",
        "create stairs",
    )

    out: dict[str, Any] = {
        "prompt_ge_2048": _test(lambda r0, _: r0["prompt_tokens"] >= 2048),
        "baseline_trace_ge_2048": _test(lambda r0, _: r0["n_tokens"] >= 2048),
        "baseline_total_ge_2048": _test(lambda r0, _: (r0["prompt_tokens"] + r0["n_tokens"]) >= 2048),
        "copy_or_format_prompt": _test(lambda r0, _: any(w in r0["prompt_text"].lower() for w in copy_words)),
        "arc_grid": _test(lambda r0, _: r0["bench"] == "arc-agi-2"),
        "ifbench": _test(lambda r0, _: r0["bench"] == "ifbench"),
        "pdbthink_prompt_ge_30k": _test(lambda r0, _: r0["bench"] == "pdbthink" and r0["prompt_tokens"] >= 30_000),
    }

    # Per-benchmark breakdown of loss rate on baseline-passed items
    benches = sorted({r0["bench"] for r0, _, _ in base_passed_rows})
    out["by_bench"] = {b: _test(lambda r0, _, bb=b: r0["bench"] == bb) for b in benches}

    # IFBench subtypes if present
    if_rows = [(r0, re_row, is_loss) for r0, re_row, is_loss in base_passed_rows if r0["bench"] == "ifbench"]
    if if_rows:
        subtypes = sorted({t for r0, _, _ in if_rows for t in r0["grading_parsed"].get("strict_per_type", {})})
        out["ifbench_subtypes_on_base_pass"] = {}
        for st in subtypes:
            fl = sum(1 for r0, _, il in if_rows if st in r0["grading_parsed"].get("strict_per_type", {}) and il)
            fn = sum(1 for r0, _, _ in if_rows if st in r0["grading_parsed"].get("strict_per_type", {}))
            nl = sum(1 for r0, _, il in if_rows if st not in r0["grading_parsed"].get("strict_per_type", {}) and il)
            nn = sum(1 for r0, _, _ in if_rows if st not in r0["grading_parsed"].get("strict_per_type", {}))
            out["ifbench_subtypes_on_base_pass"][st] = {
                "n_base_pass": fn,
                "losses": fl,
                "loss_rate": round(fl / max(1, fn), 4),
                "fisher_p_within_ifbench": round(_fisher_exact_2x2(fl, fn - fl, nl, nn - nl), 5),
            }

    # PDBThink schemas if present
    pdb_rows = [(r0, re_row, is_loss) for r0, re_row, is_loss in base_passed_rows if r0["bench"] == "pdbthink"]
    if pdb_rows:
        schemas = sorted(
            {
                str((r0["grading_parsed"].get("pdbthink_row") or {}).get("answer_schema") or "unknown")
                for r0, _, _ in pdb_rows
            }
        )
        out["pdbthink_schemas_on_base_pass"] = {}
        for sc in schemas:
            fl = sum(
                1
                for r0, _, il in pdb_rows
                if str((r0["grading_parsed"].get("pdbthink_row") or {}).get("answer_schema") or "unknown") == sc and il
            )
            fn = sum(
                1
                for r0, _, _ in pdb_rows
                if str((r0["grading_parsed"].get("pdbthink_row") or {}).get("answer_schema") or "unknown") == sc
            )
            nl = sum(
                1
                for r0, _, il in pdb_rows
                if str((r0["grading_parsed"].get("pdbthink_row") or {}).get("answer_schema") or "unknown") != sc and il
            )
            nn = sum(
                1
                for r0, _, _ in pdb_rows
                if str((r0["grading_parsed"].get("pdbthink_row") or {}).get("answer_schema") or "unknown") != sc
            )
            out["pdbthink_schemas_on_base_pass"][sc] = {
                "n_base_pass": fn,
                "losses": fl,
                "loss_rate": round(fl / max(1, fn), 4),
                "fisher_p_within_pdbthink": round(_fisher_exact_2x2(fl, fn - fl, nl, nn - nl), 5),
            }
    return out


def _compare_group(
    tok: Any,
    group_cfg: dict[str, Any],
    scan_cache: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    base_arm = group_cfg["baseline_arm"]
    edit_arms: list[str] = list(group_cfg["edited_arms"])
    all_arms = [base_arm, *edit_arms]
    benches_cfg: dict[str, Any] = group_cfg["benchmarks"]

    scanned: dict[str, dict[str, Any]] = {arm: {} for arm in all_arms}
    for bench, bcfg in benches_cfg.items():
        cap = int(bcfg.get("cap", 131072))
        for arm in all_arms:
            url = bcfg["runs"].get(arm)
            if not url:
                continue
            ck = (url, bench)
            if scan_cache is not None and ck in scan_cache:
                scanned[arm][bench] = scan_cache[ck]
            else:
                res = _scan_run(tok, url, bench, cap)
                if scan_cache is not None:
                    scan_cache[ck] = res
                scanned[arm][bench] = res

    per_arm_results: dict[str, Any] = {}
    loss_keys_by_arm: dict[str, set[str]] = {}
    loss_map_by_arm: dict[str, dict[str, dict[str, Any]]] = {}

    for edit_arm in edit_arms:
        bench_summaries: dict[str, Any] = {}
        losses_all: list[dict[str, Any]] = []
        base_pass_pairs: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
        extraction_110_totals = Counter()

        for bench in benches_cfg:
            if bench not in scanned[base_arm] or bench not in scanned[edit_arm]:
                continue
            b_run = scanned[base_arm][bench]
            e_run = scanned[edit_arm][bench]
            b_items = b_run["items"]
            e_items = e_run["items"]
            keys = sorted(set(b_items) & set(e_items))
            if not keys:
                continue

            clusters_primary: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
            clusters_pass: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
            both_pass = both_fail = wins = losses = 0
            tok_base = tok_edit = 0
            base_runaway = edit_runaway = 0
            base_exact = edit_exact = 0
            base_len = edit_len = 0
            base_sky8 = edit_sky8 = 0
            base_jais = edit_jais = 0
            base_110 = edit_110 = 0
            edit_empty_nonlen = 0
            edit_gpqa_mm = 0

            for k in keys:
                r0 = b_items[k]
                re_row = e_items[k]
                ck = r0["cluster_key"]
                w = r0["weight"]
                clusters_primary[ck][0] += r0["score"] * w
                clusters_primary[ck][1] += re_row["score"] * w
                clusters_primary[ck][2] += w

                clusters_pass[ck][0] += float(r0["passed"])
                clusters_pass[ck][1] += float(re_row["passed"])
                clusters_pass[ck][2] += 1.0

                tok_base += r0["n_tokens"]
                tok_edit += re_row["n_tokens"]
                base_runaway += int(r0["runaway_strict"])
                edit_runaway += int(re_row["runaway_strict"])
                base_exact += int(r0["has_exact_repeat"])
                edit_exact += int(re_row["has_exact_repeat"])
                base_len += int(r0["is_length_stop"])
                edit_len += int(re_row["is_length_stop"])
                base_sky8 += int(r0["detectors"]["skyrl_suffix_8"]["hit"])
                edit_sky8 += int(re_row["detectors"]["skyrl_suffix_8"]["hit"])
                base_jais += int(r0["detectors"]["jais_4copy_char"]["hit"])
                edit_jais += int(re_row["detectors"]["jais_4copy_char"]["hit"])
                base_110 += int(r0["merged_boundary_110"])
                edit_110 += int(re_row["merged_boundary_110"])
                if re_row["empty_final_content"] and not re_row["is_length_stop"] and re_row["stop_reason"] != "total_tool_time":
                    edit_empty_nonlen += 1
                if re_row["gpqa_extraction_mismatch"]:
                    edit_gpqa_mm += 1

                if r0["passed"] and re_row["passed"]:
                    both_pass += 1
                    base_pass_pairs.append((r0, re_row, False))
                elif (not r0["passed"]) and (not re_row["passed"]):
                    both_fail += 1
                elif (not r0["passed"]) and re_row["passed"]:
                    wins += 1
                else:
                    losses += 1
                    base_pass_pairs.append((r0, re_row, True))
                    cat, flags, near_miss = _classify_loss(bench, r0, re_row)
                    g0 = r0["grading_parsed"]
                    ge = re_row["grading_parsed"]
                    failed_if_strict = [
                        t for t, v in ge.get("strict_per_type", {}).items() if v < 1.0 - 1e-6
                    ]
                    failed_if_loose = [
                        t for t, v in ge.get("loose_per_type", {}).items() if v < 1.0 - 1e-6
                    ]
                    arc_diff = _arc_grid_diff(r0["final_text"], re_row["final_text"]) if bench == "arc-agi-2" else None
                    losses_all.append(
                        {
                            "arm": edit_arm,
                            "bench": bench,
                            "item_key": k,
                            "short_key": k.split("|", 1)[1] if "|" in k else k,
                            "task_id": r0["task_id"],
                            "baseline_non_repeating": not r0["has_exact_repeat"],
                            "loss_category": cat,
                            "format_near_miss": near_miss,
                            "systematic_flags": flags,
                            "prompt_tokens": r0["prompt_tokens"],
                            "arm0_tokens": r0["n_tokens"],
                            "edited_tokens": re_row["n_tokens"],
                            "arm0_turns": r0["n_turns"],
                            "edited_turns": re_row["n_turns"],
                            "arm0_score": r0["score"],
                            "edited_score": re_row["score"],
                            "arm0_stop_reason": r0["stop_reason"],
                            "edited_stop_reason": re_row["stop_reason"],
                            "arm0_has_end_think": r0["has_end_think"],
                            "edited_has_end_think": re_row["has_end_think"],
                            "edited_has_exact_repeat": re_row["has_exact_repeat"],
                            "edited_runaway_strict": re_row["runaway_strict"],
                            "edited_cheap_115": re_row["cheap_115"],
                            "edited_period": re_row["period"],
                            "edited_onset": re_row["onset_resp"],
                            "edited_detectors": re_row["detectors"],
                            "extraction_110": {
                                "merged_boundary_110": re_row["merged_boundary_110"],
                                "boundary_ctx": re_row["boundary_ctx"],
                                "empty_final_content": re_row["empty_final_content"],
                                "gpqa_extraction_mismatch": re_row["gpqa_extraction_mismatch"],
                                "arm0_indep_gpqa_post_think": r0["indep_gpqa_post_think"],
                                "edited_indep_gpqa_post_think": re_row["indep_gpqa_post_think"],
                            },
                            "gold_answer": g0.get("expected") or ge.get("expected"),
                            "arm0_stored_extracted": g0.get("stored_extracted"),
                            "edited_stored_extracted": ge.get("stored_extracted"),
                            "ifbench_failed_strict_types": failed_if_strict,
                            "ifbench_failed_loose_types": failed_if_loose,
                            "ifbench_strict_prompt_acc": ge.get("strict_prompt_accuracy"),
                            "ifbench_loose_prompt_acc": ge.get("loose_prompt_accuracy"),
                            "arc_grid_diff": arc_diff,
                            "arc_reason": ge.get("reason"),
                            "pdbthink_row": ge.get("pdbthink_row") or g0.get("pdbthink_row"),
                            "genomeqa_parsing_arm0": g0.get("genomeqa_parsing"),
                            "genomeqa_parsing_edited": ge.get("genomeqa_parsing"),
                            "grading_status_edited": ge.get("status"),
                            "grading_error_edited": ge.get("error"),
                            "prompt_preview": r0["prompt_text"][:1600],
                            "arm0_final": r0["final_text"][:1800],
                            "edited_final": re_row["final_text"][:1800],
                            "edited_reasoning_tail": re_row["reasoning_tail"][-700:],
                        }
                    )

            extraction_110_totals["base_merged_110"] += base_110
            extraction_110_totals["edit_merged_110"] += edit_110
            extraction_110_totals["edit_empty_final_non_len"] += edit_empty_nonlen
            extraction_110_totals["edit_gpqa_mismatch"] += edit_gpqa_mm

            n_p = max(1, len(keys))
            boot_primary = _paired_cluster_bootstrap([(v[0], v[1], v[2]) for v in clusters_primary.values()])
            boot_pass = _paired_cluster_bootstrap([(v[0], v[1], v[2]) for v in clusters_pass.values()])
            bench_summaries[bench] = {
                "primary_metric": b_run["primary_metric"],
                "n_paired": len(keys),
                "n_clusters": len(clusters_primary),
                "base_coverage": {"n_scored": b_run["n_scored"], "n_total": b_run["n_total"], "n_infra": b_run["n_infra_error"]},
                "edit_coverage": {"n_scored": e_run["n_scored"], "n_total": e_run["n_total"], "n_infra": e_run["n_infra_error"]},
                "primary_boot": boot_primary,
                "pass_boot": boot_pass,
                "paired_flips": {
                    "both_pass": both_pass,
                    "both_fail": both_fail,
                    "wins": wins,
                    "losses": losses,
                    "net": wins - losses,
                    "mcnemar_p": round(_mcnemar_exact_p(wins, losses), 5),
                },
                "loops": {
                    "base_runaway_strict": round(base_runaway / n_p, 5),
                    "edit_runaway_strict": round(edit_runaway / n_p, 5),
                    "base_exact_198": round(base_exact / n_p, 5),
                    "edit_exact_198": round(edit_exact / n_p, 5),
                    "base_skyrl8": round(base_sky8 / n_p, 5),
                    "edit_skyrl8": round(edit_sky8 / n_p, 5),
                    "base_jais4": round(base_jais / n_p, 5),
                    "edit_jais4": round(edit_jais / n_p, 5),
                    "base_length_stop": round(base_len / n_p, 5),
                    "edit_length_stop": round(edit_len / n_p, 5),
                },
                "tokens": {
                    "base_total": tok_base,
                    "edit_total": tok_edit,
                    "base_mean": round(tok_base / n_p, 1),
                    "edit_mean": round(tok_edit / n_p, 1),
                    "delta_pct": round(100.0 * (tok_edit - tok_base) / max(1, tok_base), 2),
                },
                "extraction_110": {
                    "base_merged_110": base_110,
                    "edit_merged_110": edit_110,
                    "edit_empty_final_non_len": edit_empty_nonlen,
                    "edit_gpqa_mismatch": edit_gpqa_mm,
                },
            }

        loss_keys_by_arm[edit_arm] = {x["item_key"] for x in losses_all}
        loss_map_by_arm[edit_arm] = {x["item_key"]: x for x in losses_all}
        losses_nonrep = [x for x in losses_all if x["baseline_non_repeating"]]
        per_arm_results[edit_arm] = {
            "per_benchmark": bench_summaries,
            "extraction_110_totals": dict(extraction_110_totals),
            "losses_summary_all": {
                "count": len(losses_all),
                "by_bench": dict(Counter(x["bench"] for x in losses_all)),
                "by_category": dict(Counter(x["loss_category"] for x in losses_all)),
                "format_near_misses": dict(Counter(x["format_near_miss"] for x in losses_all if x["format_near_miss"])),
                "by_flag": dict(Counter(f for x in losses_all for f in x["systematic_flags"])),
            },
            "losses_summary_nonrep": {
                "count": len(losses_nonrep),
                "by_bench": dict(Counter(x["bench"] for x in losses_nonrep)),
                "by_category": dict(Counter(x["loss_category"] for x in losses_nonrep)),
            },
            "systematic_enrichment": _enrichment_table(base_pass_pairs),
            "losses_items": losses_all,
        }

    # Multi-arm overlap if >= 2 edited arms
    overlap: dict[str, Any] = {}
    if len(edit_arms) >= 2:
        for i in range(len(edit_arms)):
            for j in range(i + 1, len(edit_arms)):
                a1, a2 = edit_arms[i], edit_arms[j]
                s1, s2 = loss_keys_by_arm[a1], loss_keys_by_arm[a2]
                shared = sorted(s1 & s2)
                overlap[f"{a1}__vs__{a2}"] = {
                    f"{a1}_count": len(s1),
                    f"{a2}_count": len(s2),
                    "shared_count": len(shared),
                    f"unique_{a1}": len(s1 - s2),
                    f"unique_{a2}": len(s2 - s1),
                    "union_count": len(s1 | s2),
                    "shared_items": [
                        {
                            "bench": loss_map_by_arm[a1][k]["bench"],
                            "short_key": loss_map_by_arm[a1][k]["short_key"],
                            f"{a1}_cat": loss_map_by_arm[a1][k]["loss_category"],
                            f"{a2}_cat": loss_map_by_arm[a2][k]["loss_category"],
                            f"{a1}_period": loss_map_by_arm[a1][k]["edited_period"],
                            f"{a2}_period": loss_map_by_arm[a2][k]["edited_period"],
                        }
                        for k in shared
                    ],
                }

    return {
        "group": group_cfg["group"],
        "baseline_arm": base_arm,
        "edited_arms": edit_arms,
        "results": per_arm_results,
        "overlap": overlap,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Manifest-driven deep regression forensics (#203 loop-regress).")
    parser.add_argument("--manifest", required=True, help="Path to JSON manifest file")
    parser.add_argument("--out-s3", default=None, help="Override S3 output URI from manifest")
    parser.add_argument("--out-local", default=None, help="Optional local output JSON path")
    args = parser.parse_args()

    t0 = time.monotonic()
    cfg = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    tok_s3 = cfg.get("tokenizer_s3") or MOCHI_SFT2_HF_S3
    tok = download_tokenizer(tok_s3, Path("/tmp/loopregress_tok"))

    groups_out = [_compare_group(tok, g) for g in cfg["comparisons"]]
    report = {
        "name": cfg.get("name", "audit"),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "groups": groups_out,
    }
    raw = json.dumps(report, indent=2).encode("utf-8")

    out_s3 = args.out_s3 or cfg.get("out_s3")
    if out_s3:
        ofs, op = fs_factory.url_to_fs(out_s3)
        with ofs.open(op, "wb") as f:
            f.write(raw)
        print(f"Wrote {out_s3} ({len(raw)} bytes)", flush=True)

    if args.out_local:
        Path(args.out_local).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_local).write_bytes(raw)

    # Also write to $IRIS_OUTPUT_DIR if present for easy artifact retrieval
    iris_out = os.environ.get("IRIS_OUTPUT_DIR")
    if iris_out:
        out_p = Path(iris_out) / f"{cfg.get('name', 'audit')}.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(raw)
        print(f"Wrote IRIS_OUTPUT_DIR artifact {out_p} ({len(raw)} bytes)", flush=True)

    # Print compact summary to stdout (full JSON lives in S3 + $IRIS_OUTPUT_DIR)
    print("LOOPREGRESS_SUMMARY_BEGIN", flush=True)
    compact = {
        "name": report["name"],
        "elapsed_sec": report["elapsed_sec"],
        "groups": [
            {
                "group": g["group"],
                "overlap": g["overlap"],
                "results": {
                    arm: {
                        "per_benchmark": r["per_benchmark"],
                        "extraction_110_totals": r["extraction_110_totals"],
                        "losses_summary_all": r["losses_summary_all"],
                        "losses_summary_nonrep": r["losses_summary_nonrep"],
                        "systematic_enrichment": r["systematic_enrichment"],
                    }
                    for arm, r in g["results"].items()
                },
            }
            for g in groups_out
        ],
    }
    print(json.dumps(compact, indent=2), flush=True)
    print("LOOPREGRESS_SUMMARY_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
