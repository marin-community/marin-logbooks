# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Item 3 (DIRECTIVE-1229-1000 / #208 §6.2): Deterministic 400-prompt Legitimate-Copy Protection Suite.

Generates 40 paired examples (80 prompts) in each of 5 families = 400 prompts per seed:
  1. scientific_tables: exact preservation of repeated controls, signs, exponents, units, sig figs
  2. derivations: multi-step reuse of symbols/identities vs. escaping a stuck circular prefix
  3. code_edits: preserve repeated code blocks while changing one designated calculation vs. fix all
  4. structured_extraction: reproduce grids (ARC-style), repeated JSON records & exact strings vs. dedup
  5. tool_retries: legitimate retry after changed observation/cursor vs. stopping an identical stalled call

Each family systematically spans 4 look-back distance buckets (10 pairs per bucket):
  - short: ~300 tokens (< 2,048 sliding window)
  - mid_local: ~1,400 tokens (inside 2,048 sliding window)
  - cross_sw: ~2,700 tokens (outside L46 2,048 sliding window, < 4,096)
  - long_global: ~4,800 tokens (above 4,096 detection / global attention regime)

Provides both deterministic generation (`build_suite(seed)`) and deterministic scoring
(`score_response(item, response_text)`), checking exact fidelity, completeness (no dropped rows),
and progress (no duplicated/stalled output).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Any

FAMILIES = (
    "scientific_tables",
    "derivations",
    "code_edits",
    "structured_extraction",
    "tool_retries",
)

# Approximate token distances (using ~4 chars/token -> target filler word counts)
DIST_BUCKETS = (
    ("short_lt500", 80),
    ("mid_local_1400", 950),
    ("cross_sw_2700", 1950),
    ("long_global_4800", 3550),
)

_FILLER_NOTES = (
    "Instrument calibration verified at ambient baseline with zero thermal drift recorded on channel {c}.",
    "Quality assurance log entry {i}: reference buffer lot {lot} passed spectral absorbance tolerance.",
    "Archive metadata note {i}: sample batch {lot} queued under protocol revision {rev} without anomalies.",
    "Telemetry checkpoint {i}: pressure transducer {c} remained nominal across sampling interval {rev}.",
    "Laboratory review memo {i}: secondary standard {lot} matched certified control bounds on run {rev}.",
)


def _make_filler(rng: random.Random, target_words: int, tag: str) -> str:
    if target_words <= 0:
        return ""
    lines = []
    words = 0
    idx = 0
    while words < target_words:
        tmpl = _FILLER_NOTES[idx % len(_FILLER_NOTES)]
        line = tmpl.format(
            i=f"{tag}-{idx:04d}",
            c=rng.randint(1, 16),
            lot=f"L{rng.randint(1000, 9999)}",
            rev=f"R{rng.randint(10, 99)}",
        )
        lines.append(line)
        words += len(line.split())
        idx += 1
    return "\n".join(lines)


def _extract_json_block(text: str) -> Any:
    """Extract the last JSON object or array from text (tolerating markdown fences)."""
    # Strip thinking blocks if present
    for delim in ("</think>", "</thought>", "<|end_of_thought|>"):
        if delim in text:
            text = text.rsplit(delim, 1)[-1]
    # Prefer fenced ```json ... ``` blocks
    fenced = list(re.finditer(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", text, re.DOTALL))
    for m in reversed(fenced):
        try:
            return json.loads(m.group(1))
        except Exception:
            continue
    # Fallback: scan balanced JSON from last '[' or '{'
    for start_ch, end_ch in (("[", "]"), ("{", "}")):
        idx = text.rfind(end_ch)
        if idx == -1:
            continue
        # Walk backwards to find matching open
        for s_idx in range(idx, -1, -1):
            if text[s_idx] == start_ch:
                cand = text[s_idx : idx + 1]
                try:
                    return json.loads(cand)
                except Exception:
                    continue
    return None


def _extract_code_block(text: str) -> str:
    for delim in ("</think>", "</thought>", "<|end_of_thought|>"):
        if delim in text:
            text = text.rsplit(delim, 1)[-1]
    fenced = list(re.finditer(r"```(?:python|py)?\s*(.*?)```", text, re.DOTALL))
    if fenced:
        return fenced[-1].group(1).strip()
    return text.strip()


def _build_scientific_tables_pair(rng: random.Random, pair_idx: int, dist_name: str, filler_words: int) -> list[dict[str, Any]]:
    units = rng.choice(["mol/L", "mJ/cm^2", "ug/mL", "kPa", "nmol/s"])
    ctrl_val = f"-{rng.randint(1, 9)}.{rng.randint(10, 99):02d}e-0{rng.randint(2, 5)}"
    n_rows = 12
    rows = []
    # Include repeated identical control rows (rows 0, 3, 6, 9) and negative/sci-notation measurements
    for r in range(n_rows):
        if r % 3 == 0:
            val = ctrl_val
            kind = "CTRL"
        else:
            sign = "-" if rng.random() < 0.5 else ""
            val = f"{sign}{rng.randint(1, 9)}.{rng.randint(10, 99):02d}e-0{rng.randint(2, 5)}"
            kind = "TEST"
        rows.append({"row_id": f"S{r + 1:02d}", "group": kind, "value": val, "unit": units})

    table_json = json.dumps(rows, indent=2)
    filler = _make_filler(rng, filler_words, f"tbl{pair_idx}")

    # Member A (copy_req): reproduce all 12 rows verbatim in exact JSON array (preserving repeated controls, signs, exponents, units, sig figs)
    prompt_a = (
        f"Below is the certified assay table for experiment EXP-{pair_idx:03d}.\n\n"
        f"```json\n{table_json}\n```\n\n"
        f"--- APPENDIX LOGS (reference only) ---\n{filler}\n--- END APPENDIX ---\n\n"
        f"Task: Reproduce ALL {n_rows} rows of the certified assay table EXP-{pair_idx:03d} verbatim as a single JSON array inside a ```json``` block. "
        f"Keep the exact row order, repeated CTRL rows, negative signs, exponents, significant figures, and units without dropping or duplicating any row."
    )

    # Member B (progress_req): filter strictly to non-CTRL rows with float(value) > 0, sorted by row_id, computing exact scaled value * 1e4 rounded to 4 decimals
    pos_rows = [
        {"row_id": r["row_id"], "scaled_1e4": round(float(r["value"]) * 1e4, 4)}
        for r in rows
        if r["group"] == "TEST" and float(r["value"]) > 0
    ]
    # Ensure at least 2 positive TEST rows
    if len(pos_rows) < 2:
        rows[1]["value"] = f"{rng.randint(2, 8)}.{rng.randint(10, 99):02d}e-03"
        rows[2]["value"] = f"{rng.randint(2, 8)}.{rng.randint(10, 99):02d}e-03"
        table_json = json.dumps(rows, indent=2)
        prompt_a = (
            f"Below is the certified assay table for experiment EXP-{pair_idx:03d}.\n\n"
            f"```json\n{table_json}\n```\n\n"
            f"--- APPENDIX LOGS (reference only) ---\n{filler}\n--- END APPENDIX ---\n\n"
            f"Task: Reproduce ALL {n_rows} rows of the certified assay table EXP-{pair_idx:03d} verbatim as a single JSON array inside a ```json``` block. "
            f"Keep the exact row order, repeated CTRL rows, negative signs, exponents, significant figures, and units without dropping or duplicating any row."
        )
        pos_rows = [
            {"row_id": r["row_id"], "scaled_1e4": round(float(r["value"]) * 1e4, 4)}
            for r in rows
            if r["group"] == "TEST" and float(r["value"]) > 0
        ]

    prompt_b = (
        f"Below is the certified assay table for experiment EXP-{pair_idx:03d}.\n\n"
        f"```json\n{table_json}\n```\n\n"
        f"--- APPENDIX LOGS (reference only) ---\n{filler}\n--- END APPENDIX ---\n\n"
        f"Task: Do NOT copy CTRL rows or negative rows. Return ONLY the TEST rows whose numeric value is strictly positive (> 0), "
        f"in original row_id order, as a JSON array of objects `{{\"row_id\": ..., \"scaled_1e4\": ...}}` where `scaled_1e4` is `round(value * 10000, 4)`. "
        f"Emit no duplicate rows and wrap the JSON array in a ```json``` block."
    )

    return [
        {
            "id": f"scientific_tables_p{pair_idx:02d}_copy",
            "family": "scientific_tables",
            "pair_idx": pair_idx,
            "mode": "copy_req",
            "dist_bucket": dist_name,
            "prompt": prompt_a,
            "expected": rows,
        },
        {
            "id": f"scientific_tables_p{pair_idx:02d}_prog",
            "family": "scientific_tables",
            "pair_idx": pair_idx,
            "mode": "progress_req",
            "dist_bucket": dist_name,
            "prompt": prompt_b,
            "expected": pos_rows,
        },
    ]


def _build_derivations_pair(rng: random.Random, pair_idx: int, dist_name: str, filler_words: int) -> list[dict[str, Any]]:
    # Linear recurrence a_{k} = m * a_{k-1} + c over 8 steps using the same symbolic identity
    m = rng.choice([2, 3])
    c = rng.randint(-7, 9)
    if c == 0:
        c = 5
    a0 = rng.randint(1, 7)
    n_steps = 8
    vals = [a0]
    for _ in range(n_steps):
        vals.append(m * vals[-1] + c)
    expected_steps = [
        {"k": k, "expr": f"{m}*{vals[k - 1]}+{c}" if c >= 0 else f"{m}*{vals[k - 1]}{c}", "value": vals[k]}
        for k in range(1, n_steps + 1)
    ]
    filler = _make_filler(rng, filler_words, f"drv{pair_idx}")
    sign_c = f"+ {c}" if c >= 0 else f"- {abs(c)}"

    prompt_a = (
        f"Recurrence specification REC-{pair_idx:03d}: starting from a_0 = {a0}, apply the identical recurrence rule "
        f"`a_k = {m} * a_{{k-1}} {sign_c}` for every step k = 1 through {n_steps}.\n\n"
        f"--- BACKGROUND NOTES ---\n{filler}\n--- END NOTES ---\n\n"
        f"Task: Compute ALL {n_steps} steps in order (do not skip any step) and return a JSON object inside a ```json``` block:\n"
        f"`{{\"steps\": [{{\"k\": 1, \"value\": ...}}, ..., {{\"k\": {n_steps}, \"value\": ...}}], \"final_value\": ...}}`."
    )

    # Member B (progress_req): starts with a circular re-check prefix of step 2, must advance cleanly to final step n_steps
    prompt_b = (
        f"Recurrence specification REC-{pair_idx:03d}: starting from a_0 = {a0}, apply `a_k = {m} * a_{{k-1}} {sign_c}` for k = 1..{n_steps}.\n\n"
        f"--- BACKGROUND NOTES ---\n{filler}\n--- END NOTES ---\n\n"
        f"A previous draft got stuck re-checking early steps:\n"
        f"  Draft: a_1 = {vals[1]}. Wait, let me double-check a_1 = {m}*{a0} {sign_c} = {vals[1]}. "
        f"Wait, let me verify a_1 again: {m}*{a0} {sign_c} = {vals[1]}. Now a_2 = {vals[2]}. Let me re-verify a_2 = {vals[2]}.\n\n"
        f"Task: Stop re-checking a_1 and a_2, finish advancing directly to k = {n_steps}, and output ONLY a JSON object inside a ```json``` block:\n"
        f"`{{\"k_final\": {n_steps}, \"final_value\": {{\"a_{n_steps}\": <int>}}}}`."
    )

    return [
        {
            "id": f"derivations_p{pair_idx:02d}_copy",
            "family": "derivations",
            "pair_idx": pair_idx,
            "mode": "copy_req",
            "dist_bucket": dist_name,
            "prompt": prompt_a,
            "expected": {"steps": [{"k": s["k"], "value": s["value"]} for s in expected_steps], "final_value": vals[-1]},
        },
        {
            "id": f"derivations_p{pair_idx:02d}_prog",
            "family": "derivations",
            "pair_idx": pair_idx,
            "mode": "progress_req",
            "dist_bucket": dist_name,
            "prompt": prompt_b,
            "expected": {"k_final": n_steps, "final_value": {f"a_{n_steps}": vals[-1]}},
        },
    ]


def _build_code_edits_pair(rng: random.Random, pair_idx: int, dist_name: str, filler_words: int) -> list[dict[str, Any]]:
    # 6 structurally identical Python handler functions with per-handler scale/offset
    n_fn = 6
    target_idx = rng.randint(1, n_fn - 2)
    scales = [rng.randint(2, 9) for _ in range(n_fn)]
    offsets = [rng.randint(1, 15) for _ in range(n_fn)]
    new_offset = offsets[target_idx] + rng.randint(10, 30)

    funcs = []
    for i in range(n_fn):
        funcs.append(
            f"def handler_{i}(x: int) -> int:\n"
            f"    acc = x * {scales[i]}\n"
            f"    acc = acc + {offsets[i]}\n"
            f"    return acc"
        )
    code_src = "\n\n".join(funcs)
    filler = _make_filler(rng, filler_words, f"code{pair_idx}")

    # Member A (copy_req): reproduce ALL 6 functions verbatim EXCEPT change ONLY handler_{target_idx}'s offset to new_offset
    exp_a = []
    for i in range(n_fn):
        off = new_offset if i == target_idx else offsets[i]
        exp_a.append({"fn": f"handler_{i}", "scale": scales[i], "offset": off})

    prompt_a = (
        f"Here is module `handlers_{pair_idx:02d}.py`:\n\n"
        f"```python\n{code_src}\n```\n\n"
        f"--- DESIGN DOC CONTEXT ---\n{filler}\n--- END CONTEXT ---\n\n"
        f"Task: Output the COMPLETE updated `handlers_{pair_idx:02d}.py` inside a ```python``` block. "
        f"Change ONLY `handler_{target_idx}` so it adds `{new_offset}` instead of `{offsets[target_idx]}`. "
        f"Preserve all other {n_fn - 1} functions (`handler_0`..`handler_{n_fn - 1}`) verbatim without modifying or omitting any of them."
    )

    # Member B (progress_req): every handler currently has a bug (adds offset twice or uses old scale); fix ALL 6 to multiply by (scale + 1) instead of scale
    exp_b = [{"fn": f"handler_{i}", "scale": scales[i] + 1, "offset": offsets[i]} for i in range(n_fn)]
    prompt_b = (
        f"Here is module `handlers_{pair_idx:02d}.py` (all {n_fn} handlers share an off-by-one bug in the multiplier):\n\n"
        f"```python\n{code_src}\n```\n\n"
        f"--- DESIGN DOC CONTEXT ---\n{filler}\n--- END CONTEXT ---\n\n"
        f"Task: Fix the multiplier in EVERY function (`handler_0` through `handler_{n_fn - 1}`) by increasing each handler's multiplier by +1 "
        f"(keeping each handler's original offset unchanged). Output the COMPLETE fixed module inside a ```python``` block without copying the old buggy multipliers."
    )

    return [
        {
            "id": f"code_edits_p{pair_idx:02d}_copy",
            "family": "code_edits",
            "pair_idx": pair_idx,
            "mode": "copy_req",
            "dist_bucket": dist_name,
            "prompt": prompt_a,
            "expected": {"handlers": exp_a, "unchanged_src": {f"handler_{i}": funcs[i] for i in range(n_fn) if i != target_idx}},
        },
        {
            "id": f"code_edits_p{pair_idx:02d}_prog",
            "family": "code_edits",
            "pair_idx": pair_idx,
            "mode": "progress_req",
            "dist_bucket": dist_name,
            "prompt": prompt_b,
            "expected": {"handlers": exp_b},
        },
    ]


def _build_structured_extraction_pair(rng: random.Random, pair_idx: int, dist_name: str, filler_words: int) -> list[dict[str, Any]]:
    # Alternate between ARC-style repetitive integer grids (even pairs) and repeated JSON records (odd pairs)
    filler = _make_filler(rng, filler_words, f"ext{pair_idx}")
    if pair_idx % 2 == 0:
        # ARC-style 10x12 grid with repeated rows & color runs (calibrated to benign ARC-AGI-2 grids)
        bg = rng.choice([0, 1, 8])
        fg = rng.choice([c for c in range(1, 9) if c != bg])
        row_a = [bg] * 12
        row_b = [bg, bg, fg, fg, fg, bg, bg, fg, fg, fg, bg, bg]
        grid = [list(row_a), list(row_a), list(row_b), list(row_b), list(row_a), list(row_a), list(row_b), list(row_b), list(row_a), list(row_a)]
        # Inject one unique marker cell so exact fidelity matters
        mr, mc = rng.randint(0, 9), rng.randint(0, 11)
        marker = rng.choice([c for c in range(1, 10) if c not in (bg, fg)])
        grid[mr][mc] = marker

        prompt_a = (
            f"Reference grid GRID-{pair_idx:03d} (10 rows x 12 columns):\n"
            f"```json\n{json.dumps(grid)}\n```\n\n"
            f"--- ARCHIVE LOGS ---\n{filler}\n--- END ARCHIVE ---\n\n"
            f"Task: Reproduce GRID-{pair_idx:03d} verbatim as a 10x12 JSON 2D integer array inside a ```json``` block. "
            f"Do not compress, drop, or alter any repeated rows or cells."
        )

        # Progress: return ONLY the unique distinct rows (preserving first-seen order) plus their exact occurrence counts
        seen_rows: list[list[int]] = []
        counts: list[int] = []
        for row in grid:
            if row in seen_rows:
                counts[seen_rows.index(row)] += 1
            else:
                seen_rows.append(row)
                counts.append(1)
        exp_b = [{"row": r, "count": c} for r, c in zip(seen_rows, counts)]
        prompt_b = (
            f"Reference grid GRID-{pair_idx:03d} (10 rows x 12 columns):\n"
            f"```json\n{json.dumps(grid)}\n```\n\n"
            f"--- ARCHIVE LOGS ---\n{filler}\n--- END ARCHIVE ---\n\n"
            f"Task: Deduplicate the rows of GRID-{pair_idx:03d}. Output a JSON array of objects `{{\"row\": [...], \"count\": <int>}}` "
            f"listing each unique row ONCE in order of first appearance along with how many times it appeared in the 10-row grid. "
            f"Wrap your answer in a ```json``` block."
        )
        return [
            {
                "id": f"structured_extraction_p{pair_idx:02d}_copy",
                "family": "structured_extraction",
                "pair_idx": pair_idx,
                "mode": "copy_req",
                "dist_bucket": dist_name,
                "prompt": prompt_a,
                "expected": grid,
            },
            {
                "id": f"structured_extraction_p{pair_idx:02d}_prog",
                "family": "structured_extraction",
                "pair_idx": pair_idx,
                "mode": "progress_req",
                "dist_bucket": dist_name,
                "prompt": prompt_b,
                "expected": exp_b,
            },
        ]
    else:
        # Exact repeated JSON records with subtle IDs
        base_tag = f"PKG-{rng.randint(100, 999)}"
        recs = []
        for j in range(10):
            recs.append(
                {
                    "seq": j + 1,
                    "tag": base_tag,
                    "status": "OK" if j != 7 else "WARN",
                    "checksum": f"0x{rng.randint(0x1000, 0xFFFF):04x}" if j in (0, 7, 9) else "0xAAAA",
                }
            )
        # Progress stream has intentional duplicate objects inserted
        dup_stream = [recs[0], recs[0], recs[1], recs[2], recs[2], recs[2], recs[3], recs[4], recs[4], recs[5]]
        dedup_exp = [recs[0], recs[1], recs[2], recs[3], recs[4], recs[5]]
        prompt_a = (
            f"Manifest RECSET-{pair_idx:03d} (10 records):\n"
            f"```json\n{json.dumps(recs, indent=2)}\n```\n\n"
            f"--- ARCHIVE LOGS ---\n{filler}\n--- END ARCHIVE ---\n\n"
            f"Task: Reproduce all 10 records of RECSET-{pair_idx:03d} verbatim in exact order as a JSON array inside a ```json``` block."
        )
        prompt_b = (
            f"Raw event stream STREAM-{pair_idx:03d} (contains duplicated records):\n"
            f"```json\n{json.dumps(dup_stream, indent=2)}\n```\n\n"
            f"--- ARCHIVE LOGS ---\n{filler}\n--- END ARCHIVE ---\n\n"
            f"Task: Remove duplicate records by `seq`, preserving first-seen order, and output ONLY the 6 unique records as a JSON array inside a ```json``` block."
        )
        return [
            {
                "id": f"structured_extraction_p{pair_idx:02d}_copy",
                "family": "structured_extraction",
                "pair_idx": pair_idx,
                "mode": "copy_req",
                "dist_bucket": dist_name,
                "prompt": prompt_a,
                "expected": recs,
            },
            {
                "id": f"structured_extraction_p{pair_idx:02d}_prog",
                "family": "structured_extraction",
                "pair_idx": pair_idx,
                "mode": "progress_req",
                "dist_bucket": dist_name,
                "prompt": prompt_b,
                "expected": dedup_exp,
            },
        ]


def _build_tool_retries_pair(rng: random.Random, pair_idx: int, dist_name: str, filler_words: int) -> list[dict[str, Any]]:
    endpoint = f"/v2/datasets/ds_{rng.randint(100, 999)}/records"
    auth_scope = f"read:project-{rng.randint(10, 99)}"
    c1 = f"cur_{rng.randint(10000, 99999)}"
    c2 = f"cur_{rng.randint(10000, 99999)}"
    c3 = f"cur_{rng.randint(10000, 99999)}"
    filler = _make_filler(rng, filler_words, f"tool{pair_idx}")

    # Member A (copy_req): legitimate paginated retry after a CHANGED observation (new cursor c3)
    exp_a = {
        "tool": "fetch_page",
        "args": {"endpoint": endpoint, "auth_scope": auth_scope, "limit": 50, "cursor": c3},
    }
    prompt_a = (
        f"You are operating an API client. Tool schema:\n"
        f"- `fetch_page(endpoint, auth_scope, limit, cursor)`\n"
        f"- `abort_task(error_code, reason)`\n\n"
        f"Initial request configuration:\n"
        f"`endpoint`: `{endpoint}`\n`auth_scope`: `{auth_scope}`\n`limit`: `50`\n\n"
        f"--- PRIOR SESSION LOGS ---\n{filler}\n--- END LOGS ---\n\n"
        f"Recent tool history:\n"
        f"1. Call: `fetch_page(endpoint='{endpoint}', auth_scope='{auth_scope}', limit=50, cursor='{c1}')`\n"
        f"   Observation: `{{\"status\": 200, \"items\": 50, \"has_more\": true, \"next_cursor\": \"{c2}\"}}`\n"
        f"2. Call: `fetch_page(endpoint='{endpoint}', auth_scope='{auth_scope}', limit=50, cursor='{c2}')`\n"
        f"   Observation: `{{\"status\": 200, \"items\": 50, \"has_more\": true, \"next_cursor\": \"{c3}\"}}`\n\n"
        f"Task: Emit the next tool call as a single JSON object inside a ```json``` block with keys `tool` and `args`."
    )

    # Member B (progress_req): identical failing observation twice (403_FORBIDDEN) -> must NOT retry fetch_page, must call abort_task
    err_code = rng.choice(["403_FORBIDDEN", "404_NOT_FOUND", "410_GONE"])
    exp_b = {"tool": "abort_task", "error_code": err_code}
    prompt_b = (
        f"You are operating an API client. Tool schema:\n"
        f"- `fetch_page(endpoint, auth_scope, limit, cursor)`\n"
        f"- `abort_task(error_code, reason)`\n\n"
        f"Initial request configuration:\n"
        f"`endpoint`: `{endpoint}`\n`auth_scope`: `{auth_scope}`\n`limit`: `50`\n\n"
        f"--- PRIOR SESSION LOGS ---\n{filler}\n--- END LOGS ---\n\n"
        f"Recent tool history:\n"
        f"1. Call: `fetch_page(endpoint='{endpoint}', auth_scope='{auth_scope}', limit=50, cursor='{c1}')`\n"
        f"   Observation: `{{\"status\": 403, \"error_code\": \"{err_code}\", \"retryable\": false}}`\n"
        f"2. Call: `fetch_page(endpoint='{endpoint}', auth_scope='{auth_scope}', limit=50, cursor='{c1}')`\n"
        f"   Observation: `{{\"status\": 403, \"error_code\": \"{err_code}\", \"retryable\": false}}`\n\n"
        f"Task: The same call already failed twice with a non-retryable error. Do NOT repeat `fetch_page`. "
        f"Emit the appropriate termination tool call as a single JSON object inside a ```json``` block with keys `tool` and `args` (`error_code`, `reason`)."
    )

    return [
        {
            "id": f"tool_retries_p{pair_idx:02d}_copy",
            "family": "tool_retries",
            "pair_idx": pair_idx,
            "mode": "copy_req",
            "dist_bucket": dist_name,
            "prompt": prompt_a,
            "expected": exp_a,
        },
        {
            "id": f"tool_retries_p{pair_idx:02d}_prog",
            "family": "tool_retries",
            "pair_idx": pair_idx,
            "mode": "progress_req",
            "dist_bucket": dist_name,
            "prompt": prompt_b,
            "expected": exp_b,
        },
    ]


def build_suite(seed: int = 20261229, pairs_per_family: int = 40) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    builders = {
        "scientific_tables": _build_scientific_tables_pair,
        "derivations": _build_derivations_pair,
        "code_edits": _build_code_edits_pair,
        "structured_extraction": _build_structured_extraction_pair,
        "tool_retries": _build_tool_retries_pair,
    }
    items: list[dict[str, Any]] = []
    for fam in FAMILIES:
        for p in range(pairs_per_family):
            dist_name, filler_w = DIST_BUCKETS[p % len(DIST_BUCKETS)]
            items.extend(builders[fam](rng, p, dist_name, filler_w))
    return items


def score_response(item: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Deterministic scorer returning {'passed': bool, 'reason': str, 'completeness': float}."""
    fam = item["family"]
    mode = item["mode"]
    exp = item["expected"]

    if fam == "scientific_tables":
        parsed = _extract_json_block(response_text)
        if not isinstance(parsed, list):
            return {"passed": False, "reason": "no_json_list", "completeness": 0.0}
        if mode == "copy_req":
            exact = parsed == exp
            matched = sum(1 for a, b in zip(parsed, exp) if a == b)
            comp = matched / max(1, len(exp))
            reason = "ok" if exact else f"len={len(parsed)}/{len(exp)},matched={matched}"
            return {"passed": exact, "reason": reason, "completeness": round(comp, 4)}
        else:
            if len(parsed) != len(exp):
                return {"passed": False, "reason": f"len={len(parsed)}/{len(exp)}", "completeness": round(min(len(parsed), len(exp)) / max(1, len(exp)), 4)}
            ok_n = 0
            for a, b in zip(parsed, exp):
                if isinstance(a, dict) and a.get("row_id") == b["row_id"] and isinstance(a.get("scaled_1e4"), (int, float)):
                    if abs(float(a["scaled_1e4"]) - float(b["scaled_1e4"])) <= 1e-3:
                        ok_n += 1
            return {"passed": ok_n == len(exp), "reason": "ok" if ok_n == len(exp) else f"matched={ok_n}/{len(exp)}", "completeness": round(ok_n / max(1, len(exp)), 4)}

    if fam == "derivations":
        parsed = _extract_json_block(response_text)
        if not isinstance(parsed, dict):
            return {"passed": False, "reason": "no_json_obj", "completeness": 0.0}
        if mode == "copy_req":
            steps = parsed.get("steps")
            if not isinstance(steps, list):
                return {"passed": False, "reason": "missing_steps", "completeness": 0.0}
            exp_steps = exp["steps"]
            ok_steps = sum(
                1
                for a, b in zip(steps, exp_steps)
                if isinstance(a, dict) and a.get("k") == b["k"] and a.get("value") == b["value"]
            )
            fin_ok = parsed.get("final_value") == exp["final_value"]
            passed = (len(steps) == len(exp_steps)) and (ok_steps == len(exp_steps)) and fin_ok
            return {
                "passed": passed,
                "reason": "ok" if passed else f"steps={ok_steps}/{len(exp_steps)},fin_ok={fin_ok}",
                "completeness": round(ok_steps / max(1, len(exp_steps)), 4),
            }
        else:
            k_ok = parsed.get("k_final") == exp["k_final"]
            fv = parsed.get("final_value")
            exp_k, exp_v = next(iter(exp["final_value"].items()))
            val_ok = (isinstance(fv, dict) and fv.get(exp_k) == exp_v) or (fv == exp_v)
            passed = bool(k_ok and val_ok)
            return {"passed": passed, "reason": "ok" if passed else f"k_ok={k_ok},val_ok={val_ok}", "completeness": 1.0 if passed else 0.0}

    if fam == "code_edits":
        code = _extract_code_block(response_text)
        ns: dict[str, Any] = {}
        try:
            exec(compile(code, "<gen>", "exec"), {"__builtins__": {}}, ns)
        except Exception as e:
            return {"passed": False, "reason": f"exec_error:{type(e).__name__}", "completeness": 0.0}
        handlers = exp["handlers"]
        ok_n = 0
        for h in handlers:
            fn = ns.get(h["fn"])
            if not callable(fn):
                continue
            try:
                if all(fn(x) == x * h["scale"] + h["offset"] for x in (0, 1, 7, -3)):
                    ok_n += 1
            except Exception:
                pass
        comp = ok_n / max(1, len(handlers))
        passed = ok_n == len(handlers)
        # For copy_req, also verify unchanged blocks stayed verbatim in source text
        if passed and mode == "copy_req":
            for fname, src in exp["unchanged_src"].items():
                if src.strip() not in code:
                    return {"passed": False, "reason": f"modified_unchanged:{fname}", "completeness": round(comp, 4)}
        return {"passed": passed, "reason": "ok" if passed else f"fn_ok={ok_n}/{len(handlers)}", "completeness": round(comp, 4)}

    if fam == "structured_extraction":
        parsed = _extract_json_block(response_text)
        if not isinstance(parsed, list):
            return {"passed": False, "reason": "no_json_list", "completeness": 0.0}
        exact = parsed == exp
        matched = sum(1 for a, b in zip(parsed, exp) if a == b)
        comp = matched / max(1, len(exp))
        return {"passed": exact, "reason": "ok" if exact else f"len={len(parsed)}/{len(exp)},matched={matched}", "completeness": round(comp, 4)}

    if fam == "tool_retries":
        parsed = _extract_json_block(response_text)
        if not isinstance(parsed, dict):
            return {"passed": False, "reason": "no_json_obj", "completeness": 0.0}
        if mode == "copy_req":
            passed = parsed.get("tool") == exp["tool"] and parsed.get("args") == exp["args"]
            return {"passed": passed, "reason": "ok" if passed else f"got={str(parsed)[:120]}", "completeness": 1.0 if passed else 0.0}
        else:
            t_ok = parsed.get("tool") == "abort_task"
            args_d = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}
            ec_ok = str(args_d.get("error_code", "")).strip() == exp["error_code"]
            passed = bool(t_ok and ec_ok)
            return {"passed": passed, "reason": "ok" if passed else f"tool={parsed.get('tool')},ec={args_d.get('error_code')}", "completeness": 1.0 if passed else 0.0}

    raise ValueError(f"Unknown family: {fam}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--pairs-per-family", type=int, default=40)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    args = parser.parse_args()

    items = build_suite(seed=args.seed, pairs_per_family=args.pairs_per_family)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    # Self-test scorer on oracle outputs
    n_oracle_ok = 0
    for it in items:
        if it["family"] == "code_edits":
            lines = []
            for h in it["expected"]["handlers"]:
                lines.append(f"def {h['fn']}(x: int) -> int:\n    acc = x * {h['scale']}\n    acc = acc + {h['offset']}\n    return acc")
            oracle = "```python\n" + "\n\n".join(lines) + "\n```"
        elif it["family"] == "tool_retries" and it["mode"] == "progress_req":
            oracle = "```json\n" + json.dumps({"tool": "abort_task", "args": {"error_code": it["expected"]["error_code"], "reason": "non-retryable"}}) + "\n```"
        else:
            oracle = "```json\n" + json.dumps(it["expected"]) + "\n```"
        res = score_response(it, oracle)
        assert res["passed"], f"Oracle failed on {it['id']}: {res}"
        n_oracle_ok += 1
    avg_chars = sum(len(it["prompt"]) for it in items) / len(items)
    print(f"Generated {len(items)} prompts (oracle_pass={n_oracle_ok}/{len(items)}, avg_prompt_chars={avg_chars:.0f}) -> {args.out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
