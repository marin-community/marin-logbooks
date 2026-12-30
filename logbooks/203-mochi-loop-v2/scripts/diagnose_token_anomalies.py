# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""DIRECTIVE-1230-0715 Steps 1 & 2: Diagnose SimpleQA & DS-1000 token anomalies and publish
both arms' full rollouts + per-item paired tables as private HF datasets in a new private
collection under `open-athena`.

Runs entirely in-region on `cw-us-east-08a` CPU (zero Mac S3 downloads) with OpenBao
`--secret-behavior isolate --secret-ref secret/tasks/users/me/hf-write`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import (
    SCORED_OUTCOMES,
    benchmark_scores,
    logical_samples,
    terminal_attempts,
)
from finestore.reader import ReadView
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import HfHubHTTPError
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import get_secret

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detectors_3way import detect_jais_4copy_char, detect_skyrl_suffix
from loop_onset import detect_strict_loop

FAMILY_SPECS = {
    "simpleqa-verified": {
        "h3_orth": (
            "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/"
            "marin_2026_12_10/loopv2-armH3-orth-dec2026-a2-simpleqa-verified"
        ),
        "bf16_base": (
            "s3://marin-us-east-02a/marin/evals/"
            "policy-marin-2026-12-10-mochi-sft2-step404731-simpleqa-verified-"
            "44872a5d952ac8d10aa7885513429fa2-261fe732011b-a1"
        ),
        "hf_repo": "open-athena/mochi-h3orth-token-anomalies-simpleqa",
    },
    "ds-1000": {
        "h3_orth": (
            "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/"
            "marin_2026_12_10/loopv2-armH3-orth-dec2026-ds-1000"
        ),
        "bf16_base": (
            "s3://marin-us-east-02a/marin/evals/"
            "policy-marin-2026-12-10-mochi-sft2-step404731-ds-1000-"
            "633276a406f3ec57d4c176538d10380d-261fe732011b-a1"
        ),
        "hf_repo": "open-athena/mochi-h3orth-token-anomalies-ds1000",
    },
}

DEFAULT_COLLECTION_TITLE = "mochi H3-orth token anomalies (simpleqa, ds-1000)"
DEFAULT_NAMESPACE = "open-athena"
DEFAULT_OUT_S3 = (
    "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/diagnostics/"
    "token_anomalies_simpleqa_ds1000.json"
)

# Mochi / Marin-Llama special thinking delimiter IDs (checked against token IDs when present).
END_THINK_TOKEN_IDS = frozenset({128003, 128014, 151668})

HEDGE_PATTERNS = {
    "wait": re.compile(r"\bwait\b", re.IGNORECASE),
    "double_check": re.compile(
        r"\b(double[- ]?check|re-?check|let me verify|let's verify|let me check|let's check|verify this|verify that)\b",
        re.IGNORECASE,
    ),
    "actually": re.compile(r"\bactually\b", re.IGNORECASE),
    "hold_on": re.compile(r"\bhold on\b", re.IGNORECASE),
    "hmm": re.compile(r"\bhmm+\b", re.IGNORECASE),
    "uncertain": re.compile(
        r"\b(not sure|unsure|uncertain|might be wrong|could be wrong|i'm not certain|are you sure|let me think)\b",
        re.IGNORECASE,
    ),
    "reconsider": re.compile(r"\b(alternatively|on second thought|no,\s*wait|wait,\s*no|let me reconsider)\b", re.IGNORECASE),
}

CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
DELIM_RE = re.compile(r"(</think>|</thought>|<\|end_of_thought\|>|<\|/thought\|>|<\|end_think\|>)")


def _extract_prompt_text(sample: dict[str, Any], raw_obj: dict[str, Any] | None) -> str:
    if isinstance(raw_obj, dict):
        convs = raw_obj.get("conversations") or []
        if convs:
            msgs = convs[0].get("messages") or []
            for m in msgs:
                if isinstance(m, dict) and m.get("role") == "user":
                    c = m.get("content")
                    if isinstance(c, str) and c.strip():
                        return c
            steps = convs[0].get("steps") or []
            if steps:
                t0 = (steps[0] or {}).get("turn") or {}
                pt = t0.get("prompt_text")
                if isinstance(pt, str) and pt.strip():
                    return pt
    for k in ("input", "prompt", "question"):
        v = sample.get(k)
        if isinstance(v, str) and v.strip():
            return v
    return ""


def _split_turn_tokens(r_ids: list[int], r_txt: str, c_txt: str) -> tuple[int, int]:
    """Return (reasoning_tokens, final_tokens) for a single assistant turn."""
    total = len(r_ids)
    if total == 0:
        return 0, 0
    for idx, tid in enumerate(r_ids):
        if tid in END_THINK_TOKEN_IDS:
            return idx, max(0, total - idx - 1)
    # Fallback when delimiter token is not in r_ids: proportional to structured text chars.
    rc = len(r_txt)
    cc = len(c_txt)
    if rc > 0 and cc == 0:
        return total, 0
    if cc > 0 and rc == 0:
        return 0, total
    if rc + cc > 0:
        rt = int(round(total * (rc / (rc + cc))))
        return rt, max(0, total - rt)
    return total, 0


def _count_code_drafts(texts: list[str], tool_cmds: list[str]) -> dict[str, int]:
    blocks: list[str] = []
    for t in texts:
        for m in CODE_FENCE_RE.finditer(t):
            body = re.sub(r"\s+", " ", m.group(1).strip())
            if len(body) >= 20:
                blocks.append(body)
    py_cmds = [c for c in tool_cmds if any(tok in c.lower() for tok in ("python", "pytest", "cat <<", "eof", ".py"))]
    # Count duplicate or near-duplicate code blocks / python commands.
    seen_hashes: set[str] = set()
    dup_blocks = 0
    for b in blocks:
        h = hashlib.sha1(b.encode("utf-8", errors="ignore")).hexdigest()[:12]
        if h in seen_hashes:
            dup_blocks += 1
        seen_hashes.add(h)
    # Similarity-based repeated drafts across turns (Jaccard >= 0.6 on 6-char shingles of non-empty blocks
    # OR repeated python/shell command payloads in agentic terminus-2 turns).
    shingle_sets: list[set[str]] = []
    near_dup_blocks = 0
    for b in blocks:
        sh = {b[i : i + 6] for i in range(0, max(1, len(b) - 5), 2)}
        if any(len(sh & prev) / max(1, len(sh | prev)) >= 0.60 for prev in shingle_sets):
            near_dup_blocks += 1
        shingle_sets.append(sh)

    cmd_shingles: list[set[str]] = []
    near_dup_py_cmds = 0
    for c in py_cmds:
        norm_c = re.sub(r"\s+", " ", c.strip())
        if len(norm_c) < 30:
            continue
        sh = {norm_c[i : i + 6] for i in range(0, max(1, len(norm_c) - 5), 2)}
        if any(len(sh & prev) / max(1, len(sh | prev)) >= 0.70 for prev in cmd_shingles):
            near_dup_py_cmds += 1
        cmd_shingles.append(sh)

    return {
        "n_code_blocks": len(blocks),
        "n_python_tool_cmds": len(py_cmds),
        "n_exact_dup_code_blocks": dup_blocks,
        "n_near_dup_code_blocks": near_dup_blocks,
        "n_near_dup_py_cmds": near_dup_py_cmds,
    }


def _extract_item(
    key: tuple[str, int, int],
    attempt: dict[str, Any],
    sample: dict[str, Any],
    raw_obj: dict[str, Any] | None,
    score: float,
) -> dict[str, Any]:
    prompt_ids: list[int] = []
    all_resp_ids: list[int] = []
    turn_resp_lens: list[int] = []
    reasoning_toks = 0
    final_toks = 0
    n_turns = 0
    n_tool_calls = 0
    n_conversations = 0
    finish_reasons: list[str] = []
    turn_summaries: list[dict[str, Any]] = []
    all_reasoning_parts: list[str] = []
    all_content_parts: list[str] = []
    all_parts: list[str] = []
    tool_cmds: list[str] = []
    last_reasoning = ""
    last_content = ""
    has_structured_msg = False
    first_turn_first_tok = -1
    first_turn_second_tok = -1
    first_turn_len = 0

    if isinstance(raw_obj, dict):
        convs = raw_obj.get("conversations") or []
        n_conversations = len(convs)
        for c_idx, conv in enumerate(convs):
            steps = conv.get("steps") or []
            if steps:
                for s_idx, step in enumerate(steps):
                    turn = (step or {}).get("turn") or {}
                    if c_idx == 0 and s_idx == 0:
                        prompt_ids = list(turn.get("prompt_token_ids") or conv.get("prompt_token_ids") or [])
                    r_ids = list(turn.get("response_token_ids") or [])
                    if first_turn_first_tok == -1 and r_ids:
                        first_turn_first_tok = int(r_ids[0])
                        first_turn_second_tok = int(r_ids[1]) if len(r_ids) > 1 else -1
                        first_turn_len = len(r_ids)
                    n_turns += 1
                    turn_resp_lens.append(len(r_ids))
                    all_resp_ids.extend(r_ids)
                    fr = str(turn.get("finish_reason") or (step or {}).get("finish_reason") or "")
                    if fr:
                        finish_reasons.append(fr)

                    raw_msg = (turn.get("metadata") or {}).get("evaluation_raw_message") or turn.get("message") or {}
                    r_txt = ""
                    c_txt = ""
                    tcs = []
                    if isinstance(raw_msg, dict):
                        if "content" in raw_msg or "reasoning_content" in raw_msg or "reasoning" in raw_msg:
                            has_structured_msg = True
                            r_txt = str(raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or "")
                            c_txt = str(raw_msg.get("content") or "")
                        tcs = raw_msg.get("tool_calls") or []
                    # Handle inline <|start_think|>...<|end_think|> leaked into content (e.g. ds-1000)
                    if not r_txt and c_txt:
                        dm = list(DELIM_RE.finditer(c_txt))
                        if dm:
                            r_txt = c_txt[: dm[-1].start()].replace("<|start_think|>", "").replace("<think>", "").strip()
                            c_txt = c_txt[dm[-1].end() :].strip()
                    if not tcs:
                        tcs = turn.get("tool_calls") or (step or {}).get("tool_calls") or []
                    if isinstance(tcs, list):
                        n_tool_calls += len(tcs)
                        for tc in tcs:
                            if isinstance(tc, dict):
                                fn = tc.get("function") or {}
                                args_str = str(fn.get("arguments") or tc.get("arguments") or "")
                                if args_str:
                                    tool_cmds.append(args_str)
                    # Also detect terminus-2 JSON keystrokes inside content (commands run in tmux)
                    if not tcs and '"keystrokes"' in c_txt:
                        n_tool_calls += 1
                        tool_cmds.append(c_txt)

                    rt, ft = _split_turn_tokens(r_ids, r_txt, c_txt)
                    reasoning_toks += rt
                    final_toks += ft
                    if r_txt:
                        all_reasoning_parts.append(r_txt)
                    if c_txt:
                        all_content_parts.append(c_txt)
                    last_reasoning = r_txt
                    last_content = c_txt
                    if r_txt and c_txt:
                        all_parts.append(f"<think>\n{r_txt}\n</think>\n{c_txt}")
                    elif r_txt:
                        all_parts.append(f"<think>\n{r_txt}")
                    elif c_txt:
                        all_parts.append(c_txt)
                    turn_summaries.append(
                        {
                            "conv": c_idx,
                            "step": s_idx,
                            "resp_tokens": len(r_ids),
                            "reasoning_tokens": rt,
                            "final_tokens": ft,
                            "finish_reason": fr,
                            "n_tool_calls": len(tcs) if isinstance(tcs, list) else 0,
                            "reasoning_chars": len(r_txt),
                            "content_chars": len(c_txt),
                        }
                    )
            else:
                if not prompt_ids:
                    prompt_ids = list(conv.get("prompt_token_ids") or [])
                r_ids = list(conv.get("response_token_ids") or [])
                if r_ids:
                    n_turns += 1
                    turn_resp_lens.append(len(r_ids))
                    all_resp_ids.extend(r_ids)

    resp_text = "\n".join(all_parts) if all_parts else str(sample.get("output") or "")
    if not has_structured_msg:
        delim = list(DELIM_RE.finditer(resp_text))
        if delim:
            last_reasoning = resp_text[: delim[-1].start()].replace("<think>", "").strip()
            last_content = resp_text[delim[-1].end() :].strip()
            all_reasoning_parts = [last_reasoning]
            all_content_parts = [last_content]
        else:
            last_content = resp_text.strip()
            all_content_parts = [last_content]
        if all_resp_ids and (reasoning_toks + final_toks == 0):
            reasoning_toks, final_toks = _split_turn_tokens(all_resp_ids, last_reasoning, last_content)

    attempt_outcome = str(attempt.get("outcome") or "")
    attempt_stop = str(
        attempt.get("stop_reason")
        or (raw_obj or {}).get("stop_reason")
        or (raw_obj or {}).get("finish_reason")
        or (finish_reasons[-1] if finish_reasons else "")
        or sample.get("finish_reason")
        or ""
    )
    is_length = (attempt_stop == "length") or ("length" in finish_reasons)
    is_timeout = (
        "timeout" in attempt_stop.lower()
        or "timeout" in attempt_outcome.lower()
        or any("timeout" in f.lower() for f in finish_reasons)
    )

    comp_tok_att = attempt.get("completion_tokens")
    total_resp_tokens = int(comp_tok_att) if comp_tok_att is not None else len(all_resp_ids)
    # Rescale reasoning/final tokens if completion_tokens differs slightly from sum(response_token_ids)
    if total_resp_tokens > 0 and (reasoning_toks + final_toks) == 0:
        reasoning_toks, final_toks = _split_turn_tokens(
            [0] * total_resp_tokens, "\n".join(all_reasoning_parts), "\n".join(all_content_parts)
        )
    elif total_resp_tokens > 0 and (reasoning_toks + final_toks) != total_resp_tokens:
        scale = total_resp_tokens / max(1, reasoning_toks + final_toks)
        reasoning_toks = int(round(reasoning_toks * scale))
        final_toks = max(0, total_resp_tokens - reasoning_toks)

    # #203 3-detector loop suite (run per-turn and take strongest match so multi-turn boundaries don't split loops)
    strict_m = None
    skyrl_m = detect_skyrl_suffix([], minimum_occurrences=8)
    for tr_len_i, step_ids in enumerate(
        [
            list(((s or {}).get("turn") or {}).get("response_token_ids") or [])
            for conv in ((raw_obj or {}).get("conversations") or [])
            for s in (conv.get("steps") or [])
        ]
        or ([all_resp_ids] if all_resp_ids else [])
    ):
        if len(step_ids) >= 16:
            m_t = detect_strict_loop(step_ids)
            if m_t is not None and (strict_m is None or m_t.run_len > strict_m.run_len):
                strict_m = m_t
            s8 = detect_skyrl_suffix(step_ids, minimum_occurrences=8)
            if s8.hit and not skyrl_m.hit:
                skyrl_m = s8
    jais_m = detect_jais_4copy_char(resp_text) if len(resp_text) >= 16 else None

    # Hedging / re-verification phrases (inside reasoning AND separately inside all output text)
    full_reasoning = "\n".join(all_reasoning_parts)
    full_content = "\n".join(all_content_parts)
    hedge_counts = {name: len(pat.findall(full_reasoning)) for name, pat in HEDGE_PATTERNS.items()}
    hedge_total = sum(hedge_counts.values())
    hedge_all_text = sum(len(pat.findall(full_reasoning + "\n" + full_content)) for pat in HEDGE_PATTERNS.values())

    code_stats = _count_code_drafts(all_reasoning_parts + all_content_parts, tool_cmds)
    prompt_text = _extract_prompt_text(sample, raw_obj)

    return {
        "item_key": f"{key[0]}|{key[1]}|{key[2]}",
        "dataset": str(key[0]),
        "source_row": str(key[1]),
        "trial_num": str(key[2]),
        "task_id": str(attempt.get("task_id") or ""),
        "score": float(score),
        "outcome": attempt_outcome,
        "stop_reason": attempt_stop,
        "attempt_retry": int(attempt.get("retry") or 0),
        "n_conversations": max(1, n_conversations),
        "n_turns": max(1, n_turns),
        "n_tool_calls": int(n_tool_calls),
        "prompt_tokens": len(prompt_ids),
        "resp_tokens": total_resp_tokens,
        "reasoning_tokens": int(reasoning_toks),
        "final_tokens": int(final_toks),
        "reasoning_chars": len(full_reasoning),
        "final_chars": len(full_content),
        "first_turn_first_tok": int(first_turn_first_tok),
        "first_turn_second_tok": int(first_turn_second_tok),
        "first_turn_len": int(first_turn_len),
        "is_length_stop": bool(is_length),
        "is_timeout": bool(is_timeout),
        "empty_final": not bool(last_content.strip()),
        "loop_strict": bool(strict_m is not None),
        "loop_strict_period": int(strict_m.period) if strict_m is not None else 0,
        "loop_strict_runaway": bool(strict_m is not None and strict_m.reaches_end),
        "loop_skyrl": bool(skyrl_m is not None and skyrl_m.hit),
        "loop_jais": bool(jais_m is not None and jais_m.hit),
        "hedge_total": int(hedge_total),
        "hedge_all_text": int(hedge_all_text),
        "hedge_counts": hedge_counts,
        **code_stats,
        "prompt_text": prompt_text,
        "reasoning_text": full_reasoning,
        "final_text": full_content,
        "last_final_text": last_content,
        "resp_text": resp_text,
        "turn_summaries_json": json.dumps(turn_summaries),
    }


def scan_run(run_dir: str) -> dict[str, Any]:
    run_dir = run_dir.rstrip("/")
    results_path = f"{run_dir}/results"
    fs_r, rec_p = fs_factory.url_to_fs(f"{run_dir}/record.json")
    rec_status = "unknown"
    if fs_r.exists(rec_p):
        rec = read_record(f"{run_dir}/record.json")
        rec_status = str(getattr(rec, "status", "unknown"))
        if rec.results_path:
            results_path = rec.results_path

    reader = ReadView(results_path)
    attempts = terminal_attempts(reader)
    scores_map = benchmark_scores(reader, include_trials=True)
    _, bench_score = max(scores_map.items(), key=lambda kv: kv[1].coverage.n_scored)
    primary_metric = str(bench_score.protocol.primary_metric)
    primary_score_recorded = float(bench_score.metrics.get(primary_metric, 0.0))
    primary_trials = bench_score.primary_trials or {}
    samples_by_key = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}

    scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]
    blob_names = [attempts[k]["result_blob"] for k in scored_keys if attempts[k].get("result_blob")]
    blobs: dict[str, bytes] = {}
    for i in range(0, len(blob_names), 256):
        blobs.update(reader.read_blobs(blob_names[i : i + 256]))

    items: dict[str, dict[str, Any]] = {}
    for k in scored_keys:
        att = attempts[k]
        dataset, source_row, trial_num = k
        sample = samples_by_key.get((f"{dataset}/{trial_num}/{att['retry']}", att["task_id"])) or {}
        blob_name = att.get("result_blob")
        raw_obj = None
        if blob_name and blob_name in blobs:
            try:
                raw_obj = json.loads(blobs[blob_name])
            except Exception:
                raw_obj = None
        p_entry = primary_trials.get(k)
        if p_entry is not None:
            score = float(p_entry[0]) if isinstance(p_entry, (tuple, list)) else float(p_entry)
        else:
            score = float(sample.get("score", 0.0) or 0.0)
        rec_item = _extract_item(k, att, sample, raw_obj, score)
        items[rec_item["item_key"]] = rec_item

    return {
        "run_dir": run_dir,
        "status": rec_status,
        "primary_metric": primary_metric,
        "primary_score_recorded": primary_score_recorded,
        "n_scored": len(items),
        "items": items,
    }


def _quantiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "sum": round(float(arr.sum()), 1),
        "p10": round(float(np.percentile(arr, 10)), 1),
        "p25": round(float(np.percentile(arr, 25)), 1),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p75": round(float(np.percentile(arr, 75)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "max": round(float(arr.max()), 1),
    }


def analyze_paired(family: str, base_run: dict[str, Any], h3_run: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    shared_keys = sorted(set(base_run["items"]) & set(h3_run["items"]))
    paired_rows: list[dict[str, Any]] = []
    buckets: dict[str, list[dict[str, Any]]] = {"win": [], "loss": [], "both_pass": [], "both_fail": []}

    for k in shared_keys:
        b = base_run["items"][k]
        h = h3_run["items"][k]
        bp = b["score"] >= 0.5
        hp = h["score"] >= 0.5
        if hp and not bp:
            cell = "win"
        elif bp and not hp:
            cell = "loss"
        elif bp and hp:
            cell = "both_pass"
        else:
            cell = "both_fail"

        row = {
            "family": family,
            "item_key": k,
            "source_row": b["source_row"],
            "trial_num": b["trial_num"],
            "task_id": b["task_id"],
            "outcome_cell": cell,
            "base_score": b["score"],
            "h3_score": h["score"],
            "delta_score": h["score"] - b["score"],
            "base_resp_tokens": b["resp_tokens"],
            "h3_resp_tokens": h["resp_tokens"],
            "delta_resp_tokens": h["resp_tokens"] - b["resp_tokens"],
            "base_reasoning_tokens": b["reasoning_tokens"],
            "h3_reasoning_tokens": h["reasoning_tokens"],
            "delta_reasoning_tokens": h["reasoning_tokens"] - b["reasoning_tokens"],
            "base_final_tokens": b["final_tokens"],
            "h3_final_tokens": h["final_tokens"],
            "delta_final_tokens": h["final_tokens"] - b["final_tokens"],
            "base_n_turns": b["n_turns"],
            "h3_n_turns": h["n_turns"],
            "delta_n_turns": h["n_turns"] - b["n_turns"],
            "base_n_tool_calls": b["n_tool_calls"],
            "h3_n_tool_calls": h["n_tool_calls"],
            "delta_n_tool_calls": h["n_tool_calls"] - b["n_tool_calls"],
            "base_n_conversations": b["n_conversations"],
            "h3_n_conversations": h["n_conversations"],
            "base_attempt_retry": b["attempt_retry"],
            "h3_attempt_retry": h["attempt_retry"],
            "base_stop_reason": b["stop_reason"],
            "h3_stop_reason": h["stop_reason"],
            "base_is_length": b["is_length_stop"],
            "h3_is_length": h["is_length_stop"],
            "base_is_timeout": b["is_timeout"],
            "h3_is_timeout": h["is_timeout"],
            "base_empty_final": b["empty_final"],
            "h3_empty_final": h["empty_final"],
            "base_loop_strict": b["loop_strict"],
            "h3_loop_strict": h["loop_strict"],
            "base_loop_skyrl": b["loop_skyrl"],
            "h3_loop_skyrl": h["loop_skyrl"],
            "base_loop_jais": b["loop_jais"],
            "h3_loop_jais": h["loop_jais"],
            "base_hedge_total": b["hedge_total"],
            "h3_hedge_total": h["hedge_total"],
            "delta_hedge_total": h["hedge_total"] - b["hedge_total"],
            "base_hedge_all_text": b["hedge_all_text"],
            "h3_hedge_all_text": h["hedge_all_text"],
            "base_first_tok": b["first_turn_first_tok"],
            "h3_first_tok": h["first_turn_first_tok"],
            "base_n_code_blocks": b["n_code_blocks"],
            "h3_n_code_blocks": h["n_code_blocks"],
            "base_n_python_tool_cmds": b["n_python_tool_cmds"],
            "h3_n_python_tool_cmds": h["n_python_tool_cmds"],
            "base_n_near_dup_code_blocks": b["n_near_dup_code_blocks"],
            "h3_n_near_dup_code_blocks": h["n_near_dup_code_blocks"],
            "base_n_near_dup_py_cmds": b["n_near_dup_py_cmds"],
            "h3_n_near_dup_py_cmds": h["n_near_dup_py_cmds"],
            "prompt_text": b["prompt_text"] or h["prompt_text"],
            "base_reasoning_text": b["reasoning_text"],
            "h3_reasoning_text": h["reasoning_text"],
            "base_final_text": b["final_text"],
            "h3_final_text": h["final_text"],
            "base_turn_summaries_json": b["turn_summaries_json"],
            "h3_turn_summaries_json": h["turn_summaries_json"],
        }
        paired_rows.append(row)
        buckets[cell].append(row)

    total_base_tok = sum(r["base_resp_tokens"] for r in paired_rows)
    total_h3_tok = sum(r["h3_resp_tokens"] for r in paired_rows)
    total_delta_tok = total_h3_tok - total_base_tok
    total_delta_reas = sum(r["delta_reasoning_tokens"] for r in paired_rows)
    total_delta_final = sum(r["delta_final_tokens"] for r in paired_rows)

    def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0}
        b_tok = sum(r["base_resp_tokens"] for r in rows)
        h_tok = sum(r["h3_resp_tokens"] for r in rows)
        d_tok = h_tok - b_tok
        return {
            "n": len(rows),
            "base_tokens": _quantiles([r["base_resp_tokens"] for r in rows]),
            "h3_tokens": _quantiles([r["h3_resp_tokens"] for r in rows]),
            "delta_tokens_sum": d_tok,
            "delta_tokens_pct": round(100.0 * d_tok / max(1, b_tok), 2),
            "share_of_total_delta_pct": round(100.0 * d_tok / total_delta_tok, 2) if total_delta_tok else 0.0,
            "pct_items_longer": round(100.0 * sum(1 for r in rows if r["delta_resp_tokens"] > 0) / len(rows), 2),
            "base_reasoning_mean": round(float(np.mean([r["base_reasoning_tokens"] for r in rows])), 1),
            "h3_reasoning_mean": round(float(np.mean([r["h3_reasoning_tokens"] for r in rows])), 1),
            "delta_reasoning_sum": sum(r["delta_reasoning_tokens"] for r in rows),
            "base_final_mean": round(float(np.mean([r["base_final_tokens"] for r in rows])), 1),
            "h3_final_mean": round(float(np.mean([r["h3_final_tokens"] for r in rows])), 1),
            "delta_final_sum": sum(r["delta_final_tokens"] for r in rows),
            "base_turns_mean": round(float(np.mean([r["base_n_turns"] for r in rows])), 2),
            "h3_turns_mean": round(float(np.mean([r["h3_n_turns"] for r in rows])), 2),
            "base_tool_calls_mean": round(float(np.mean([r["base_n_tool_calls"] for r in rows])), 2),
            "h3_tool_calls_mean": round(float(np.mean([r["h3_n_tool_calls"] for r in rows])), 2),
            "base_convs_gt1": sum(1 for r in rows if r["base_n_conversations"] > 1),
            "h3_convs_gt1": sum(1 for r in rows if r["h3_n_conversations"] > 1),
            "base_retries": sum(1 for r in rows if r["base_attempt_retry"] > 0),
            "h3_retries": sum(1 for r in rows if r["h3_attempt_retry"] > 0),
            "base_len_stops": sum(1 for r in rows if r["base_is_length"]),
            "h3_len_stops": sum(1 for r in rows if r["h3_is_length"]),
            "base_timeouts": sum(1 for r in rows if r["base_is_timeout"]),
            "h3_timeouts": sum(1 for r in rows if r["h3_is_timeout"]),
            "base_empty_final": sum(1 for r in rows if r["base_empty_final"]),
            "h3_empty_final": sum(1 for r in rows if r["h3_empty_final"]),
            "base_loop_strict": sum(1 for r in rows if r["base_loop_strict"]),
            "h3_loop_strict": sum(1 for r in rows if r["h3_loop_strict"]),
            "base_loop_skyrl": sum(1 for r in rows if r["base_loop_skyrl"]),
            "h3_loop_skyrl": sum(1 for r in rows if r["h3_loop_skyrl"]),
            "base_loop_jais": sum(1 for r in rows if r["base_loop_jais"]),
            "h3_loop_jais": sum(1 for r in rows if r["h3_loop_jais"]),
            "base_hedge_mean": round(float(np.mean([r["base_hedge_total"] for r in rows])), 2),
            "h3_hedge_mean": round(float(np.mean([r["h3_hedge_total"] for r in rows])), 2),
            "base_code_blocks_mean": round(float(np.mean([r["base_n_code_blocks"] for r in rows])), 2),
            "h3_code_blocks_mean": round(float(np.mean([r["h3_n_code_blocks"] for r in rows])), 2),
            "base_py_cmds_mean": round(float(np.mean([r["base_n_python_tool_cmds"] for r in rows])), 2),
            "h3_py_cmds_mean": round(float(np.mean([r["h3_n_python_tool_cmds"] for r in rows])), 2),
            "base_near_dup_code_mean": round(float(np.mean([r["base_n_near_dup_code_blocks"] for r in rows])), 2),
            "h3_near_dup_code_mean": round(float(np.mean([r["h3_n_near_dup_code_blocks"] for r in rows])), 2),
            "base_near_dup_py_cmds_mean": round(float(np.mean([r["base_n_near_dup_py_cmds"] for r in rows])), 2),
            "h3_near_dup_py_cmds_mean": round(float(np.mean([r["h3_n_near_dup_py_cmds"] for r in rows])), 2),
            "base_hedge_all_mean": round(float(np.mean([r["base_hedge_all_text"] for r in rows])), 2),
            "h3_hedge_all_mean": round(float(np.mean([r["h3_hedge_all_text"] for r in rows])), 2),
            "n_win": sum(1 for r in rows if r["outcome_cell"] == "win"),
            "n_loss": sum(1 for r in rows if r["outcome_cell"] == "loss"),
            "n_both_pass": sum(1 for r in rows if r["outcome_cell"] == "both_pass"),
            "n_both_fail": sum(1 for r in rows if r["outcome_cell"] == "both_fail"),
        }

    # Baseline length quartile stratification
    b_lens = np.asarray([r["base_resp_tokens"] for r in paired_rows], dtype=np.float64)
    q_edges = np.quantile(b_lens, [0.0, 0.25, 0.50, 0.75, 1.0])
    by_base_quartile: dict[str, Any] = {}
    for qi in range(4):
        lo, hi = q_edges[qi], q_edges[qi + 1]
        if qi < 3:
            sub = [r for r in paired_rows if lo <= r["base_resp_tokens"] < hi]
        else:
            sub = [r for r in paired_rows if lo <= r["base_resp_tokens"] <= hi]
        by_base_quartile[f"Q{qi+1}_{int(lo)}-{int(hi)}"] = _summarize_group(sub)

    # Breakdown by timeout transition (especially critical for ds-1000!)
    timeout_transitions: dict[str, list[dict[str, Any]]] = {
        "base_ok_h3_ok": [],
        "base_timeout_h3_ok": [],
        "base_ok_h3_timeout": [],
        "base_timeout_h3_timeout": [],
    }
    for r in paired_rows:
        bt, ht = r["base_is_timeout"], r["h3_is_timeout"]
        key_t = f"base_{'timeout' if bt else 'ok'}_h3_{'timeout' if ht else 'ok'}"
        timeout_transitions[key_t].append(r)

    # Breakdown by thinking-entry transition (did Arm H3-orth flip zero-thinking items into <think>?)
    think_transitions: dict[str, list[dict[str, Any]]] = {
        "base_no_think_h3_no_think": [],
        "base_no_think_h3_think": [],
        "base_think_h3_no_think": [],
        "base_think_h3_think": [],
    }
    for r in paired_rows:
        bt = r["base_reasoning_tokens"] > 0
        ht = r["h3_reasoning_tokens"] > 0
        kt = f"base_{'think' if bt else 'no_think'}_h3_{'think' if ht else 'no_think'}"
        think_transitions[kt].append(r)

    first_tok_base = Counter(r["base_first_tok"] for r in paired_rows).most_common(10)
    first_tok_h3 = Counter(r["h3_first_tok"] for r in paired_rows).most_common(10)

    # Breakdown by stop-reason pairs
    stop_pairs = Counter((r["base_stop_reason"], r["h3_stop_reason"]) for r in paired_rows)

    # Hedge cue breakdown
    hedge_by_cue = {}
    for cue in HEDGE_PATTERNS:
        b_c = sum(base_run["items"][r["item_key"]]["hedge_counts"][cue] for r in paired_rows)
        h_c = sum(h3_run["items"][r["item_key"]]["hedge_counts"][cue] for r in paired_rows)
        hedge_by_cue[cue] = {"base_sum": b_c, "h3_sum": h_c, "ratio": round(h_c / max(1, b_c), 2)}

    # Top +delta and -delta concrete examples
    top_plus = sorted(paired_rows, key=lambda r: r["delta_resp_tokens"], reverse=True)[:10]
    top_minus = sorted(paired_rows, key=lambda r: r["delta_resp_tokens"])[:5]

    def _compact_ex(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "item_key": r["item_key"],
            "outcome_cell": r["outcome_cell"],
            "base_score": r["base_score"],
            "h3_score": r["h3_score"],
            "base_tok": r["base_resp_tokens"],
            "h3_tok": r["h3_resp_tokens"],
            "delta_tok": r["delta_resp_tokens"],
            "base_reas": r["base_reasoning_tokens"],
            "h3_reas": r["h3_reasoning_tokens"],
            "base_fin": r["base_final_tokens"],
            "h3_fin": r["h3_final_tokens"],
            "base_turns": r["base_n_turns"],
            "h3_turns": r["h3_n_turns"],
            "base_tools": r["base_n_tool_calls"],
            "h3_tools": r["h3_n_tool_calls"],
            "base_stop": r["base_stop_reason"],
            "h3_stop": r["h3_stop_reason"],
            "base_hedge": r["base_hedge_total"],
            "h3_hedge": r["h3_hedge_total"],
            "base_loops": [r["base_loop_strict"], r["base_loop_skyrl"], r["base_loop_jais"]],
            "h3_loops": [r["h3_loop_strict"], r["h3_loop_skyrl"], r["h3_loop_jais"]],
            "prompt_excerpt": r["prompt_text"][:260],
            "base_final_excerpt": r["base_final_text"][:220],
            "h3_final_excerpt": r["h3_final_text"][:220],
            "base_reas_tail": r["base_reasoning_text"][-260:],
            "h3_reas_tail": r["h3_reasoning_text"][-260:],
        }

    summary = {
        "family": family,
        "n_paired": len(paired_rows),
        "base_score_mean": round(100.0 * float(np.mean([r["base_score"] for r in paired_rows])), 2),
        "h3_score_mean": round(100.0 * float(np.mean([r["h3_score"] for r in paired_rows])), 2),
        "delta_score_pp": round(100.0 * float(np.mean([r["delta_score"] for r in paired_rows])), 2),
        "total_base_tokens": total_base_tok,
        "total_h3_tokens": total_h3_tok,
        "total_delta_tokens": total_delta_tok,
        "total_delta_tokens_pct": round(100.0 * total_delta_tok / max(1, total_base_tok), 2),
        "delta_reasoning_share_pct": round(100.0 * total_delta_reas / total_delta_tok, 2) if total_delta_tok else 0.0,
        "delta_final_share_pct": round(100.0 * total_delta_final / total_delta_tok, 2) if total_delta_tok else 0.0,
        "overall": _summarize_group(paired_rows),
        "by_outcome": {cell: _summarize_group(rows) for cell, rows in buckets.items()},
        "by_base_length_quartile": by_base_quartile,
        "by_timeout_transition": {k: _summarize_group(v) for k, v in timeout_transitions.items() if v},
        "by_thinking_transition": {k: _summarize_group(v) for k, v in think_transitions.items() if v},
        "first_token_id_top10": {
            "base": [[int(tok), int(cnt)] for tok, cnt in first_tok_base],
            "h3": [[int(tok), int(cnt)] for tok, cnt in first_tok_h3],
        },
        "stop_reason_pairs": {f"{a}->{b}": c for (a, b), c in stop_pairs.most_common(12)},
        "hedge_by_cue": hedge_by_cue,
        "top_plus_examples": [_compact_ex(r) for r in top_plus],
        "top_minus_examples": [_compact_ex(r) for r in top_minus],
    }
    return summary, paired_rows


def _build_dataset_card(family: str, summary: dict[str, Any], h3_uri: str, base_uri: str) -> str:
    ov = summary["overall"]
    by_o = summary["by_outcome"]
    return f"""---
license: other
task_categories:
- text-generation
tags:
- mochi
- loop-intervention
- h3-orth
- token-anomaly
- marin-logbooks-203
---

# Mochi SFT2 `Arm H3-orth` vs. BF16 Baseline — `{family}` Paired Rollouts & Token Anomaly Audit

Private diagnostic dataset for `marin-community/marin-logbooks#203` (`DIRECTIVE-1230-0715`).

## Summary (`n = {summary['n_paired']}` paired items)

- **Primary score:** BF16 baseline `{summary['base_score_mean']:.2f}%` → `Arm H3-orth` **`{summary['h3_score_mean']:.2f}%`** (`{summary['delta_score_pp']:+.2f} pp`)
- **Total response tokens:** `{summary['total_base_tokens']:,}` → **`{summary['total_h3_tokens']:,}`** (`{summary['total_delta_tokens']:+,}`, **`{summary['total_delta_tokens_pct']:+.2f}%`**)
- **Reasoning vs. Final token share of Δ:** reasoning `{summary['delta_reasoning_share_pct']:.1f}%`, final `{summary['delta_final_share_pct']:.1f}%`
- **Median tokens (`p50`):** `{ov['base_tokens']['p50']}` → `{ov['h3_tokens']['p50']}`; **`p95`:** `{ov['base_tokens']['p95']}` → `{ov['h3_tokens']['p95']}`; **% items longer:** `{ov['pct_items_longer']:.1f}%`
- **Mean assistant turns / tool calls:** turns `{ov['base_turns_mean']}` → `{ov['h3_turns_mean']}`, tool calls `{ov['base_tool_calls_mean']}` → `{ov['h3_tool_calls_mean']}`

## Breakdown by Outcome Cell

| Cell | n | Base Mean Tok | H3-orth Mean Tok | Δ Tokens (%) | Share of Total Δ | Base→H3 Turns | Base→H3 Timeouts | Base→H3 Len Stops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(
        f"| `{cell}` | {d['n']} | {d['base_tokens']['mean']} | {d['h3_tokens']['mean']} | {d['delta_tokens_sum']:+,} ({d['delta_tokens_pct']:+.1f}%) | {d['share_of_total_delta_pct']:.1f}% | {d['base_turns_mean']}→{d['h3_turns_mean']} | {d['base_timeouts']}→{d['h3_timeouts']} | {d['base_len_stops']}→{d['h3_len_stops']} |"
        for cell, d in by_o.items()
        if d.get("n", 0) > 0
    ) + f"""

## Files

- `data/paired_summary.parquet` — 1 row per paired item with full token/turn/loop/hedge/code metrics + both arms' reasoning & final texts
- `data/h3_orth_rollouts.parquet` — full `Arm H3-orth` rollouts (`{h3_uri}`)
- `data/bf16_baseline_rollouts.parquet` — full canonical unmodified SFT2 `step-404731` BF16 rollouts (`{base_uri}`)
- `diagnostic_summary.json` — full aggregate breakdown and top-Δ examples
"""


def _rollouts_to_table(items_map: dict[str, dict[str, Any]], arm_label: str) -> pa.Table:
    rows = []
    for k in sorted(items_map):
        it = items_map[k]
        rows.append(
            {
                "arm": arm_label,
                "item_key": it["item_key"],
                "dataset": it["dataset"],
                "source_row": it["source_row"],
                "trial_num": it["trial_num"],
                "task_id": it["task_id"],
                "score": it["score"],
                "outcome": it["outcome"],
                "stop_reason": it["stop_reason"],
                "attempt_retry": it["attempt_retry"],
                "n_conversations": it["n_conversations"],
                "n_turns": it["n_turns"],
                "n_tool_calls": it["n_tool_calls"],
                "prompt_tokens": it["prompt_tokens"],
                "resp_tokens": it["resp_tokens"],
                "reasoning_tokens": it["reasoning_tokens"],
                "final_tokens": it["final_tokens"],
                "is_length_stop": it["is_length_stop"],
                "is_timeout": it["is_timeout"],
                "empty_final": it["empty_final"],
                "loop_strict": it["loop_strict"],
                "loop_strict_period": it["loop_strict_period"],
                "loop_skyrl": it["loop_skyrl"],
                "loop_jais": it["loop_jais"],
                "hedge_total": it["hedge_total"],
                "n_code_blocks": it["n_code_blocks"],
                "n_python_tool_cmds": it["n_python_tool_cmds"],
                "n_near_dup_code_blocks": it["n_near_dup_code_blocks"],
                "prompt_text": it["prompt_text"],
                "reasoning_text": it["reasoning_text"],
                "final_text": it["final_text"],
                "resp_text": it["resp_text"],
                "turn_summaries_json": it["turn_summaries_json"],
            }
        )
    return pa.Table.from_pylist(rows)


def upload_private_datasets_and_collection(
    results: dict[str, dict[str, Any]],
    collection_title: str,
    namespace: str,
) -> dict[str, Any]:
    token = get_secret("HF_RESTRICTED_WRITE_TOKEN") or get_secret("HF_TOKEN")
    if not token:
        raise RuntimeError("Missing HF write token (HF_RESTRICTED_WRITE_TOKEN / HF_TOKEN)")
    api = HfApi(token=token)
    uploaded_repos: dict[str, dict[str, Any]] = {}

    for family, res in results.items():
        repo_id = FAMILY_SPECS[family]["hf_repo"]
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
        info = api.dataset_info(repo_id)
        if not info.private:
            raise ValueError(f"Refusing to upload to non-private dataset repo {repo_id}")

        with tempfile.TemporaryDirectory(prefix=f"hf-{family}-") as tmpdir:
            tmp = Path(tmpdir)
            paired_pq = tmp / "paired_summary.parquet"
            h3_pq = tmp / "h3_orth_rollouts.parquet"
            base_pq = tmp / "bf16_baseline_rollouts.parquet"
            summary_json = tmp / "diagnostic_summary.json"
            readme_md = tmp / "README.md"

            pq.write_table(pa.Table.from_pylist(res["paired_rows"]), paired_pq, compression="zstd")
            pq.write_table(_rollouts_to_table(res["h3_run"]["items"], "armH3-orth"), h3_pq, compression="zstd")
            pq.write_table(_rollouts_to_table(res["base_run"]["items"], "sft2-bf16-baseline"), base_pq, compression="zstd")
            summary_json.write_text(json.dumps(res["summary"], indent=2), encoding="utf-8")
            readme_md.write_text(
                _build_dataset_card(
                    family,
                    res["summary"],
                    FAMILY_SPECS[family]["h3_orth"],
                    FAMILY_SPECS[family]["bf16_base"],
                ),
                encoding="utf-8",
            )

            ops = [
                CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_md)),
                CommitOperationAdd(path_in_repo="diagnostic_summary.json", path_or_fileobj=str(summary_json)),
                CommitOperationAdd(path_in_repo="data/paired_summary.parquet", path_or_fileobj=str(paired_pq)),
                CommitOperationAdd(path_in_repo="data/h3_orth_rollouts.parquet", path_or_fileobj=str(h3_pq)),
                CommitOperationAdd(path_in_repo="data/bf16_baseline_rollouts.parquet", path_or_fileobj=str(base_pq)),
            ]
            commit = api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=ops,
                commit_message=f"Upload {family} Arm H3-orth vs BF16 baseline paired rollouts and token anomaly audit (#203)",
            )
            post_info = api.dataset_info(repo_id)
            assert post_info.private, f"Post-upload privacy check failed for {repo_id}"
            uploaded_repos[family] = {
                "repo_id": repo_id,
                "url": f"https://huggingface.co/datasets/{repo_id}",
                "private": bool(post_info.private),
                "sha": str(getattr(commit, "oid", post_info.sha)),
            }
            print(f"[hf] Uploaded PRIVATE dataset {repo_id} @ {uploaded_repos[family]['sha']}", flush=True)

    # Try creating the private HF collection; if HF_RESTRICTED_WRITE_TOKEN lacks collections scope,
    # also try HF_TOKEN (if distinct), and otherwise report the 403 cleanly so datasets + S3 JSON still persist.
    col_tokens: list[tuple[str, str]] = [("primary", token)]
    alt_token = get_secret("HF_TOKEN")
    if alt_token and alt_token != token:
        col_tokens.append(("HF_TOKEN", alt_token))

    col_post = None
    col_errors: list[str] = []
    for label, tok in col_tokens:
        col_api = HfApi(token=tok)
        try:
            col = col_api.create_collection(
                title=collection_title,
                namespace=namespace,
                description="Logbooks #203 (DIRECTIVE-1230-0715): paired Arm H3-orth vs BF16 SFT2 rollouts for SimpleQA (+24% tok) & DS-1000 (+42% tok).",
                private=True,
                exists_ok=True,
            )
            for family, meta in uploaded_repos.items():
                s = results[family]["summary"]
                col_api.add_collection_item(
                    collection_slug=col.slug,
                    item_id=meta["repo_id"],
                    item_type="dataset",
                    note=(
                        f"{family} (n={s['n_paired']}): score {s['base_score_mean']:.2f}%->{s['h3_score_mean']:.2f}% "
                        f"({s['delta_score_pp']:+.2f}pp), tokens {s['total_delta_tokens_pct']:+.2f}%."
                    ),
                    exists_ok=True,
                )
            col_post = col_api.get_collection(col.slug)
            assert col_post.private, f"Post-upload privacy check failed for collection {col.slug}"
            print(f"[hf] Created PRIVATE collection https://huggingface.co/collections/{col_post.slug} via {label}", flush=True)
            break
        except HfHubHTTPError as exc:
            status = getattr(getattr(exc, "response", None), "status_code", "unknown")
            col_errors.append(f"{label}: HTTP {status} on /api/collections")
            print(f"[hf] Collection create failed via {label}: HTTP {status}", flush=True)

    return {
        "collection_slug": col_post.slug if col_post is not None else None,
        "collection_url": f"https://huggingface.co/collections/{col_post.slug}" if col_post is not None else None,
        "collection_private": bool(col_post.private) if col_post is not None else None,
        "collection_errors": col_errors,
        "datasets": uploaded_repos,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose SimpleQA & DS-1000 token anomalies and upload to private HF collection.")
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    parser.add_argument("--upload-hf", action="store_true")
    parser.add_argument("--collection-title", default=DEFAULT_COLLECTION_TITLE)
    parser.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    args = parser.parse_args()

    t0 = time.time()
    configure_coreweave_s3()

    results: dict[str, dict[str, Any]] = {}
    report: dict[str, Any] = {"families": {}}
    for family, spec in FAMILY_SPECS.items():
        print(f"[diag] Scanning {family} H3-orth ({spec['h3_orth']})...", flush=True)
        h3_run = scan_run(spec["h3_orth"])
        print(f"[diag] Scanning {family} BF16 base ({spec['bf16_base']})...", flush=True)
        base_run = scan_run(spec["bf16_base"])
        summary, paired_rows = analyze_paired(family, base_run, h3_run)
        results[family] = {"h3_run": h3_run, "base_run": base_run, "summary": summary, "paired_rows": paired_rows}
        report["families"][family] = summary
        print(
            f"[diag] {family}: n={summary['n_paired']} score {summary['base_score_mean']:.2f}%->{summary['h3_score_mean']:.2f}% "
            f"({summary['delta_score_pp']:+.2f}pp) tok {summary['total_base_tokens']:,}->{summary['total_h3_tokens']:,} "
            f"({summary['total_delta_tokens_pct']:+.2f}%) reas_share={summary['delta_reasoning_share_pct']:.1f}% "
            f"fin_share={summary['delta_final_share_pct']:.1f}%",
            flush=True,
        )

    compact = {
        "families": {
            fam: {k: v for k, v in s.items() if k not in ("top_plus_examples", "top_minus_examples")}
            for fam, s in report["families"].items()
        },
    }
    print("DIAG_COMPACT_BEGIN", flush=True)
    print(json.dumps(compact, indent=2), flush=True)
    print("DIAG_COMPACT_END", flush=True)
    for fam, s in report["families"].items():
        print(f"=== TOP PLUS EXAMPLES: {fam} ===", flush=True)
        for ex in s["top_plus_examples"][:6]:
            print(json.dumps(ex), flush=True)

    if args.upload_hf:
        report["hf_upload"] = upload_private_datasets_and_collection(
            results,
            collection_title=args.collection_title,
            namespace=args.namespace,
        )
        print("HF_UPLOAD_BEGIN", flush=True)
        print(json.dumps(report["hf_upload"], indent=2), flush=True)
        print("HF_UPLOAD_END", flush=True)

    report["elapsed_seconds"] = round(time.time() - t0, 1)

    ofs, op = fs_factory.url_to_fs(args.out_s3)
    with ofs.open(op, "wb") as f:
        f.write(json.dumps(report, indent=2).encode("utf-8"))
    print(f"[diag] Wrote report to {args.out_s3}", flush=True)

    out_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if out_dir:
        out_p = Path(out_dir) / "token_anomalies_report.json"
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
