#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate an MXFP8 Mochi server against its BF16 parent on a fixed prompt set.

Measures:
1. Teacher-forced token logprobs (via /v1/completions with echo=True, prompt_logprobs=20):
   - mean abs logprob diff across all prompt tokens
   - p95 / p99 / max abs logprob diff
   - mean signed diff (delta NLL / cross-entropy)
   - forward KL divergence over top-20 support + Schulman KL on teacher-forced tokens
2. Short greedy generation agreement (temperature=0.0, max_tokens=64):
   - exact-match rate across prompts
   - mean matching token prefix length
   - token-level match rate
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import urllib.request
from pathlib import Path
from typing import Any

from rigging.filesystem.buckets import filesystem_for

FIXED_PROMPTS: list[dict[str, str]] = [
    {
        "id": "math_algebra",
        "prompt": (
            "Solve the system of equations step by step:\n"
            "3x + 2y - z = 7\n"
            "x - y + 4z = 11\n"
            "2x + 3y + 2z = 14\n"
            "Solution:\n"
        ),
    },
    {
        "id": "math_number_theory",
        "prompt": (
            "Find the remainder when 7^2026 + 11^2026 is divided by 13. "
            "Use Fermat's Little Theorem and show each step clearly.\n"
        ),
    },
    {
        "id": "code_python_dp",
        "prompt": (
            "Write a Python function `longest_increasing_subsequence(nums: list[int]) -> list[int]` "
            "that runs in O(n log n) time and returns one actual longest strictly increasing subsequence.\n"
            "```python\n"
        ),
    },
    {
        "id": "code_rust_lifetimes",
        "prompt": (
            "Explain why the following Rust function fails borrow checking and show the minimal idiomatic fix:\n"
            "```rust\n"
            "fn longest<'a>(x: &'a str, y: &str) -> &'a str {\n"
            "    if x.len() > y.len() { x } else { y }\n"
            "}\n"
            "```\n"
        ),
    },
    {
        "id": "science_physics",
        "prompt": (
            "A uniform solid sphere of mass M and radius R rolls without slipping down an incline "
            "of angle theta. Derive its linear acceleration down the ramp using Lagrangian mechanics.\n"
        ),
    },
    {
        "id": "science_bio",
        "prompt": (
            "Compare the mechanisms of CRISPR-Cas9 base editing (CBE and ABE) versus prime editing "
            "in terms of DNA break types, off-target profiles, and achievable edit classes.\n"
        ),
    },
    {
        "id": "reasoning_logic",
        "prompt": (
            "Five people (A, B, C, D, E) sit in a row of five chairs numbered 1 to 5. "
            "A is not at either end. B sits immediately to the left of C. D sits in chair 1 or 5. "
            "E sits between A and D. Determine all valid seating arrangements.\n"
        ),
    },
    {
        "id": "tool_call_json",
        "prompt": (
            "You have a tool `search_files(directory: str, pattern: str, max_results: int)`. "
            "Return a single valid JSON object representing a tool call to search `/var/log/nginx` "
            "for `502 Bad Gateway` with at most 25 results:\n"
        ),
    },
    {
        "id": "bash_debugging",
        "prompt": (
            "A Linux service fails to bind to port 443 with `EACCES` even though no other process "
            "is listening on port 443. List the three most likely root causes and the exact command "
            "to diagnose each one.\n"
        ),
    },
    {
        "id": "sql_window",
        "prompt": (
            "Given a PostgreSQL table `orders(order_id, customer_id, created_at, amount_cents)`, "
            "write a SQL query returning each customer's rolling 7-day spend and rank by total spend.\n"
            "```sql\n"
        ),
    },
    {
        "id": "factual_history",
        "prompt": (
            "Summarize the Treaty of Westphalia (1648), its key territorial and religious provisions, "
            "and why political scientists treat it as a milestone in state sovereignty.\n"
        ),
    },
    {
        "id": "formal_lean",
        "prompt": (
            "In Lean 4, prove that for all natural numbers n, n + 0 = n and 0 + n = n using induction:\n"
            "```lean\n"
        ),
    },
]


def _post_json(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_json(url: str, timeout: float = 60.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _write_json(url: str, payload: dict[str, Any]) -> None:
    fs, path = filesystem_for(url)
    parent = path.rsplit("/", 1)[0]
    if hasattr(fs, "makedirs"):
        try:
            fs.makedirs(parent, exist_ok=True)
        except Exception:
            pass
    with fs.open(path, "wb") as f:
        f.write((json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def _read_json(url: str) -> dict[str, Any]:
    fs, path = filesystem_for(url)
    with fs.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def collect_server_outputs(
    base_url: str,
    model_name: str | None = None,
    greedy_max_tokens: int = 64,
    prompt_logprobs_k: int = 20,
) -> dict[str, Any]:
    base = base_url.rstrip("/")
    if model_name is None:
        models = _get_json(f"{base}/v1/models")
        model_name = models["data"][0]["id"]

    records: list[dict[str, Any]] = []
    for item in FIXED_PROMPTS:
        # 1. Teacher-forced prompt logprobs
        tf_resp = _post_json(
            f"{base}/v1/completions",
            {
                "model": model_name,
                "prompt": item["prompt"],
                "max_tokens": 1,
                "temperature": 0.0,
                "echo": True,
                "logprobs": 1,
                "prompt_logprobs": prompt_logprobs_k,
            },
        )
        choice = tf_resp["choices"][0]
        # vLLM returns prompt_logprobs on choice (list[dict[tok_id, {logprob, rank, decoded_token}] | None])
        # and/or choice["logprobs"]["token_logprobs"] + ["tokens"]
        raw_prompt_lp = choice.get("prompt_logprobs")
        lp_obj = choice.get("logprobs") or {}
        tokens = lp_obj.get("tokens") or []
        token_logprobs = lp_obj.get("token_logprobs") or []

        # Strip the 1 generated token from echo=True if present
        n_prompt_tokens = len(raw_prompt_lp) if isinstance(raw_prompt_lp, list) else max(0, len(tokens) - 1)
        tf_tokens = tokens[:n_prompt_tokens]
        tf_token_logprobs = token_logprobs[:n_prompt_tokens]

        # Compact top-k per position for KL calculation
        topk_per_pos: list[dict[str, float] | None] = []
        if isinstance(raw_prompt_lp, list):
            for entry in raw_prompt_lp:
                if entry is None:
                    topk_per_pos.append(None)
                else:
                    topk_per_pos.append(
                        {str(tid): float(info["logprob"]) for tid, info in entry.items()}
                    )

        # 2. Short greedy generation
        gen_resp = _post_json(
            f"{base}/v1/completions",
            {
                "model": model_name,
                "prompt": item["prompt"],
                "max_tokens": greedy_max_tokens,
                "temperature": 0.0,
                "logprobs": 1,
            },
        )
        g_choice = gen_resp["choices"][0]
        g_lp = g_choice.get("logprobs") or {}
        records.append(
            {
                "id": item["id"],
                "prompt": item["prompt"],
                "tf_tokens": tf_tokens,
                "tf_token_logprobs": tf_token_logprobs,
                "tf_topk_logprobs": topk_per_pos,
                "greedy_text": g_choice.get("text", ""),
                "greedy_tokens": g_lp.get("tokens") or [],
                "greedy_finish_reason": g_choice.get("finish_reason"),
            }
        )

    return {
        "model_name": model_name,
        "base_url": base_url,
        "greedy_max_tokens": greedy_max_tokens,
        "prompt_logprobs_k": prompt_logprobs_k,
        "num_prompts": len(records),
        "records": records,
    }


def compare_outputs(ref: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    ref_by_id = {r["id"]: r for r in ref["records"]}
    cand_by_id = {r["id"]: r for r in cand["records"]}

    abs_diffs: list[float] = []
    signed_diffs: list[float] = []
    schulman_kls: list[float] = []
    topk_kls: list[float] = []

    exact_greedy_matches = 0
    prefix_match_lens: list[int] = []
    token_match_total = 0
    token_compare_total = 0
    per_prompt: list[dict[str, Any]] = []

    for pid, r in ref_by_id.items():
        c = cand_by_id[pid]
        r_lps = r["tf_token_logprobs"]
        c_lps = c["tf_token_logprobs"]
        n = min(len(r_lps), len(c_lps))
        p_abs: list[float] = []
        p_signed: list[float] = []
        p_topk_kl: list[float] = []

        for i in range(n):
            rlp, clp = r_lps[i], c_lps[i]
            if rlp is None or clp is None:
                continue
            d = float(rlp) - float(clp)
            ad = abs(d)
            abs_diffs.append(ad)
            signed_diffs.append(d)
            p_abs.append(ad)
            p_signed.append(d)
            # Schulman k3 estimator: exp(log q - log p) - (log q - log p) - 1 >= 0
            log_ratio = float(clp) - float(rlp)
            schulman_kls.append(math.exp(max(min(log_ratio, 20.0), -20.0)) - log_ratio - 1.0)

        r_topk = r.get("tf_topk_logprobs") or []
        c_topk = c.get("tf_topk_logprobs") or []
        for i in range(min(len(r_topk), len(c_topk))):
            rt, ct = r_topk[i], c_topk[i]
            if not rt or not ct:
                continue
            common = set(rt.keys()) & set(ct.keys())
            if not common:
                continue
            # Forward KL(p_ref || p_cand) over shared top-k support (renormalized)
            p_raw = {k: math.exp(rt[k]) for k in common}
            q_raw = {k: math.exp(ct[k]) for k in common}
            p_sum = sum(p_raw.values())
            q_sum = sum(q_raw.values())
            if p_sum <= 0 or q_sum <= 0:
                continue
            kl = sum(
                (p_raw[k] / p_sum) * math.log((p_raw[k] / p_sum) / max(q_raw[k] / q_sum, 1e-30))
                for k in common
            )
            kl = max(0.0, kl)
            topk_kls.append(kl)
            p_topk_kl.append(kl)

        r_gt = r["greedy_tokens"]
        c_gt = c["greedy_tokens"]
        exact = r["greedy_text"] == c["greedy_text"]
        if exact:
            exact_greedy_matches += 1
        pref = 0
        for a, b in zip(r_gt, c_gt):
            if a == b:
                pref += 1
            else:
                break
        prefix_match_lens.append(pref)
        m_len = max(len(r_gt), len(c_gt), 1)
        tok_matches = sum(1 for a, b in zip(r_gt, c_gt) if a == b)
        token_match_total += tok_matches
        token_compare_total += m_len

        per_prompt.append(
            {
                "id": pid,
                "num_tf_tokens": len(p_abs),
                "mean_abs_lp_diff": statistics.fmean(p_abs) if p_abs else 0.0,
                "max_abs_lp_diff": max(p_abs) if p_abs else 0.0,
                "mean_signed_lp_diff": statistics.fmean(p_signed) if p_signed else 0.0,
                "mean_topk_kl": statistics.fmean(p_topk_kl) if p_topk_kl else 0.0,
                "greedy_exact_match": exact,
                "greedy_prefix_match_tokens": pref,
                "greedy_token_match_rate": tok_matches / m_len,
            }
        )

    abs_sorted = sorted(abs_diffs)
    def _pct(vals: list[float], p: float) -> float:
        if not vals:
            return 0.0
        idx = min(len(vals) - 1, int(round(p * (len(vals) - 1))))
        return vals[idx]

    return {
        "ref_model": ref["model_name"],
        "cand_model": cand["model_name"],
        "num_prompts": len(per_prompt),
        "num_tf_tokens": len(abs_diffs),
        "mean_abs_lp_diff": statistics.fmean(abs_diffs) if abs_diffs else 0.0,
        "p95_abs_lp_diff": _pct(abs_sorted, 0.95),
        "p99_abs_lp_diff": _pct(abs_sorted, 0.99),
        "max_abs_lp_diff": max(abs_diffs) if abs_diffs else 0.0,
        "mean_signed_lp_diff_delta_nll": statistics.fmean(signed_diffs) if signed_diffs else 0.0,
        "mean_topk_kl": statistics.fmean(topk_kls) if topk_kls else 0.0,
        "max_topk_kl": max(topk_kls) if topk_kls else 0.0,
        "mean_schulman_kl": statistics.fmean(schulman_kls) if schulman_kls else 0.0,
        "greedy_exact_match_count": exact_greedy_matches,
        "greedy_exact_match_rate": exact_greedy_matches / max(len(per_prompt), 1),
        "greedy_mean_prefix_match_tokens": statistics.fmean(prefix_match_lens) if prefix_match_lens else 0.0,
        "greedy_token_match_rate": token_match_total / max(token_compare_total, 1),
        "per_prompt": per_prompt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect or compare Mochi BF16 vs MXFP8 logprobs & greedy outputs.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="Query a vLLM server and save logprobs + greedy outputs.")
    p_col.add_argument("--base-url", required=True)
    p_col.add_argument("--model", default=None)
    p_col.add_argument("--out", required=True)
    p_col.add_argument("--greedy-max-tokens", type=int, default=64)

    p_cmp = sub.add_parser("compare", help="Compare saved BF16 reference and MXFP8 candidate outputs.")
    p_cmp.add_argument("--ref", required=True)
    p_cmp.add_argument("--cand", required=True)
    p_cmp.add_argument("--out", required=True)

    args = parser.parse_args()
    if args.cmd == "collect":
        out = collect_server_outputs(
            base_url=args.base_url,
            model_name=args.model,
            greedy_max_tokens=args.greedy_max_tokens,
        )
        _write_json(args.out, out)
        print(f"Saved {out['num_prompts']} prompt records to {args.out}")
    elif args.cmd == "compare":
        ref = _read_json(args.ref)
        cand = _read_json(args.cand)
        report = compare_outputs(ref, cand)
        _write_json(args.out, report)
        summary = {k: v for k, v in report.items() if k != "per_prompt"}
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
