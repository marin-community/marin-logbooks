#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""DIRECTIVE-1230-1110 Item 2: Standing-rule logprob-mismatch gate for Arm H3-orth-posgate128
MXFP8 + DSpark k=4 vs. BF16 posgate128 reference on cw-us-east-08a.

Boots in parallel:
  1. BF16 posgate128 reference (16x GB200, TP1/DP16/EP16, FULL_AND_PIECEWISE CUDA graphs ON)
  2. MXFP8 + DSpark k=4 + sticky posgate128 candidate (8x GB200, TP1/DP8/EP8, deep_gemm, FULL_AND_PIECEWISE)

Measures:
  - Exact Arm D 12-prompt FIXED_PROMPTS logprob/KL/TV/greedy parity (apples-to-apples vs Arm D tolerance)
  - Extra 4 long-context (>300 tok) prompts so parity is ALSO verified in the active pos_gate=1.0
    (pos >= 256) regime where Arm C + F2 + F1 SAE are active under MXFP8 + DSpark
  - DSpark k=4 acceptance rate & mean accepted length
Saves full report to S3.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from iris.rpc import job_pb2
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_mxfp8 import FIXED_PROMPTS, _post_json, _write_json, collect_server_outputs, compare_outputs

BF16_YAML = Path("logbooks/203-mochi-loop-v2/configs/Mochi-SFT2-step404731-posgate128-BF16-ref.yaml")
MXFP8_YAML = Path("logbooks/203-mochi-loop-v2/configs/Mochi-SFT2-step404731-posgate128-MXFP8-tool7200-DSpark-sticky.yaml")
OUT_DIR = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/exports/mochi-sft2-step404731-posgate128-mxfp8/validation"

# Long-context prompts (>320 tokens) so teacher-forced & greedy tokens exercise pos >= 256 (pos_gate = 1.0)!
LONG_PROMPTS: list[dict[str, str]] = [
    {
        "id": "long_math_pos256",
        "prompt": (
            "Consider a sequence of integers defined by a_0 = 1, a_1 = 3, and a_n = 4*a_{n-1} - a_{n-2} for n >= 2. "
            "Recall that Pell-type recurrences connect directly to solutions of x^2 - 3y^2 = 1 and Chebyshev polynomials "
            "of the first and second kind. We want to analyze divisibility, closed-form Binet expressions, and modular "
            "periodicity across primes p = 5, 7, 11, 13, 17, 19, 23, 29, 31. First let us list the first twelve terms: "
            "a_0 = 1, a_1 = 3, a_2 = 11, a_3 = 41, a_4 = 153, a_5 = 571, a_6 = 2131, a_7 = 7953, a_8 = 29681, a_9 = 110771, "
            "a_10 = 413403, a_11 = 1542841. Notice how the ratio a_{n+1}/a_n rapidly approaches 2 + sqrt(3) = 3.73205080757. "
            "Moreover, if we form the companion matrix M = [[4, -1], [1, 0]], its trace is 4 and its determinant is 1, so "
            "M^k satisfies Cassini-style identities a_{n+1}*a_{n-1} - a_n^2 = -2 for all n >= 1. Let us verify: "
            "11*1 - 3^2 = 2? Wait: 11*1 - 9 = +2; 41*3 - 11^2 = 123 - 121 = +2; 153*11 - 41^2 = 1683 - 1681 = +2. "
            "Indeed a_{n+1}*a_{n-1} - a_n^2 = +2 for every n >= 1. Now suppose we define b_n = (a_n + a_{n-1})/2 for n >= 1. "
            "Compute b_1 through b_6, prove that b_n satisfies the exact same linear recurrence as a_n, and determine "
            "the exact remainder of a_2026 modulo 13 step by step:\n"
        ),
    },
    {
        "id": "long_code_pos256",
        "prompt": (
            "You are reviewing a distributed Python worker pool that processes streaming Parquet partitions from S3. "
            "Each worker fetches a partition key, verifies its SHA-256 checksum against a manifest, decodes records in "
            "batches of 4,096 rows, applies schema normalization (casting int32 columns to int64, stripping trailing "
            "whitespace from UTF-8 strings, replacing NaN floats with null), and writes compacted ZSTD-compressed output "
            "shards back to a staging prefix before atomically swapping the manifest pointer. Under heavy concurrency, "
            "operators observed three intermittent bugs: (1) occasional duplicate rows when a worker times out after "
            "uploading a staging shard but before reporting completion to the coordinator; (2) memory growth over 6 hours "
            "caused by retaining PyArrow memory pools across failed retries; and (3) rare deadlocks when two workers "
            "compete for the same local SQLite lease database on NFS. Below is the simplified worker loop sketch:\n"
            "```python\n"
            "def process_partition(part_id, manifest, client, lease_db):\n"
            "    lease = lease_db.acquire(part_id, ttl=120)\n"
            "    data = client.download(manifest[part_id].uri)\n"
            "    table = normalize_table(pq.read_table(data))\n"
            "    out_uri = f'{manifest.stage_prefix}/{part_id}.parquet'\n"
            "    client.upload(out_uri, table)\n"
            "    manifest.commit(part_id, out_uri)\n"
            "    lease_db.release(lease)\n"
            "```\n"
            "Identify the exact root cause of all three bugs and write a corrected, idempotent Python implementation:\n"
        ),
    },
    {
        "id": "long_science_pos256",
        "prompt": (
            "In structural biology and cryo-EM single-particle analysis, reconstructing a 3D Coulomb potential map of a "
            "flexible macromolecular complex at sub-3 Angstrom resolution requires balancing signal-to-noise ratio, "
            "beam-induced motion, contrast transfer function (CTF) estimation, and conformational heterogeneity. "
            "During data collection on a 300 kV Titan Krios with a direct electron detector operating in counting mode, "
            "total electron fluence is typically limited to 40-60 e-/A^2 fractionated across 40-60 movie frames so that "
            "dose weighting attenuates high-frequency Fourier components damaged in later frames. After patch motion "
            "correction and per-micrograph CTF fitting, particle picking yields 1.2 million raw particles, which are "
            "subjected to iterative 2D classification to remove ice contamination, carbon edges, and dissociated subunits. "
            "Suppose a membrane-bound ABC transporter adopts an inward-facing apo conformation, an ATP-bound occluded "
            "conformation, and an outward-facing post-hydrolysis conformation within the same vitrified grid, while the "
            "detergent micelle contributes strong low-frequency density that dominates global alignment. Explain step by "
            "step how you would use signal subtraction, focused 3D classification without alignment, and 3D variability "
            "analysis to resolve all three states and verify absence of overfitting via gold-standard FSC:\n"
        ),
    },
    {
        "id": "long_loop_onset_pos256",
        "prompt": (
            "<|start_think|>\nLet me check the candidate values carefully. Case 1: x = 1 gives 1 + 2 = 3, which is odd. "
            "Case 2: x = 2 gives 4 + 2 = 6, which is even. Case 3: x = 3 gives 9 + 2 = 11, which is prime. "
            "Wait, let me double check Case 3. For x = 3, 3^2 + 2 = 11. Wait, let me double check Case 3 again. "
            "For x = 3, 3^2 + 2 = 11. Wait, let me double check Case 3 again. For x = 3, 3^2 + 2 = 11. "
            "Wait, let me double check Case 3 again. For x = 3, 3^2 + 2 = 11. Wait, let me double check Case 3 again. "
            "For x = 3, 3^2 + 2 = 11. Wait, let me double check Case 3 again. For x = 3, 3^2 + 2 = 11. "
            "Wait, let me double check Case 3 again. For x = 3, 3^2 + 2 = 11. Wait, let me double check Case 3 again. "
            "For x = 3, 3^2 + 2 = 11. Wait, let me double check Case 3 again. For x = 3, 3^2 + 2 = 11. "
            "Wait, let me double check Case 3 again. For x = 3, 3^2 + 2 = 11. Wait, let me double check Case 3 again. "
            "For x = 3, 3^2 + 2 = 11. Wait, let me double check Case 3 again. For x = 3, 3^2 + 2 = 11. "
            "Wait, let me double check Case 3 again. For x = 3, 3^2 + 2 = 11. Wait, let me double check Case 3 again. "
            "For x = 3, 3^2 + 2 = 11. Wait, let me double check Case 3 again. For x = 3, 3^2 + 2 = 11. "
        ),
    },
]


def _collect_custom(base_url: str, prompts: list[dict[str, str]], model_name: str, greedy_max_tokens: int = 64) -> dict[str, Any]:
    base = base_url.rstrip("/")
    records: list[dict[str, Any]] = []
    for item in prompts:
        tf_resp = _post_json(
            f"{base}/v1/completions",
            {
                "model": model_name,
                "prompt": item["prompt"],
                "max_tokens": 1,
                "temperature": 0.0,
                "echo": True,
                "logprobs": 1,
                "prompt_logprobs": 20,
            },
        )
        choice = tf_resp["choices"][0]
        raw_prompt_lp = choice.get("prompt_logprobs")
        lp_obj = choice.get("logprobs") or {}
        tokens = lp_obj.get("tokens") or []
        token_logprobs = lp_obj.get("token_logprobs") or []
        n_prompt_tokens = len(raw_prompt_lp) if isinstance(raw_prompt_lp, list) else max(0, len(tokens) - 1)
        topk_per_pos: list[dict[str, float] | None] = []
        if isinstance(raw_prompt_lp, list):
            for entry in raw_prompt_lp:
                topk_per_pos.append(None if entry is None else {str(tid): float(info["logprob"]) for tid, info in entry.items()})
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
                "tf_tokens": tokens[:n_prompt_tokens],
                "tf_token_logprobs": token_logprobs[:n_prompt_tokens],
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
        "prompt_logprobs_k": 20,
        "num_prompts": len(records),
        "records": records,
    }


def _compute_topk_tv(ref: dict[str, Any], cand: dict[str, Any]) -> dict[str, float]:
    ref_by_id = {r["id"]: r for r in ref["records"]}
    cand_by_id = {r["id"]: r for r in cand["records"]}
    tvs: list[float] = []
    for pid, r in ref_by_id.items():
        c = cand_by_id[pid]
        for rt, ct in zip(r.get("tf_topk_logprobs") or [], c.get("tf_topk_logprobs") or []):
            if not rt or not ct:
                continue
            keys = set(rt.keys()) | set(ct.keys())
            p_raw = {k: math.exp(rt[k]) if k in rt else 0.0 for k in keys}
            q_raw = {k: math.exp(ct[k]) if k in ct else 0.0 for k in keys}
            p_sum, q_sum = sum(p_raw.values()), sum(q_raw.values())
            if p_sum <= 0 or q_sum <= 0:
                continue
            tvs.append(0.5 * sum(abs(p_raw[k] / p_sum - q_raw[k] / q_sum) for k in keys))
    tvs_sorted = sorted(tvs)
    p95 = tvs_sorted[min(len(tvs_sorted) - 1, int(round(0.95 * (len(tvs_sorted) - 1))))] if tvs_sorted else 0.0
    return {
        "mean_topk_tv": statistics.fmean(tvs) if tvs else 0.0,
        "p95_topk_tv": p95,
        "max_topk_tv": max(tvs) if tvs else 0.0,
    }


def _scrape_spec_metrics(metrics_url: str | None, base_url: str) -> dict[str, float]:
    urls = ([metrics_url] if metrics_url else []) + [base_url.rstrip("/").removesuffix("/v1") + "/metrics"]
    text = ""
    for u in urls:
        try:
            with urllib.request.urlopen(u, timeout=15.0) as resp:
                text = resp.read().decode("utf-8", errors="ignore")
                if "spec_decode" in text:
                    break
        except Exception:
            continue
    totals: dict[str, float] = {}
    for metric in (
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
    ):
        pat = re.compile(rf"^{re.escape(metric)}(?:\{{[^}}]*\}})?\s+([0-9eE.+-]+)$", re.MULTILINE)
        totals[metric] = sum(float(m.group(1)) for m in pat.finditer(text))
    return totals


def _measure_dspark_acceptance(base_url: str, model_id: str, metrics_url: str | None) -> dict[str, Any]:
    root = base_url.rstrip("/").removesuffix("/v1")
    before = _scrape_spec_metrics(metrics_url, base_url)
    t0 = time.monotonic()

    def _gen(idx: int) -> int:
        item = FIXED_PROMPTS[idx % len(FIXED_PROMPTS)]
        resp = _post_json(
            f"{root}/v1/completions",
            {"model": model_id, "prompt": item["prompt"], "max_tokens": 256, "temperature": 1.0, "top_p": 0.95},
            timeout=300.0,
        )
        return int((resp.get("usage") or {}).get("completion_tokens", 0))

    with ThreadPoolExecutor(max_workers=8) as pool:
        toks = list(pool.map(_gen, range(16)))
    elapsed = time.monotonic() - t0
    after = _scrape_spec_metrics(metrics_url, base_url)
    d_drafts = after["vllm:spec_decode_num_drafts_total"] - before["vllm:spec_decode_num_drafts_total"]
    d_draft_toks = after["vllm:spec_decode_num_draft_tokens_total"] - before["vllm:spec_decode_num_draft_tokens_total"]
    d_acc_toks = after["vllm:spec_decode_num_accepted_tokens_total"] - before["vllm:spec_decode_num_accepted_tokens_total"]
    return {
        "num_requests": 16,
        "total_completion_tokens": sum(toks),
        "elapsed_seconds": round(elapsed, 2),
        "agg_tok_per_s": round(sum(toks) / elapsed, 2) if elapsed > 0 else None,
        "drafts": d_drafts,
        "draft_tokens": d_draft_toks,
        "accepted_tokens": d_acc_toks,
        "acceptance_rate_pct": round(100.0 * d_acc_toks / d_draft_toks, 2) if d_draft_toks > 0 else None,
        "mean_accept_length": round(1.0 + d_acc_toks / d_drafts, 3) if d_drafts > 0 else None,
        "metrics_url": metrics_url,
    }


def main() -> None:
    configure_coreweave_s3()
    accel = AcceleratorChoice(
        platform=Platform.GPU,
        gpu_type="GB200",
        gpu_count=4,
        region="us-east-08a",
        target_cluster="cw-us-east-08a",
    )
    bf16_model = load_model_config(BF16_YAML)
    mxfp8_model = load_model_config(MXFP8_YAML)

    bf16_cfg = inference_config_for_model(
        bf16_model,
        accel,
        env_vars={},
        priority=job_pb2.PRIORITY_BAND_INTERACTIVE,
        api_model=bf16_model.name,
        secret_refs=("secret/tasks/users/me/hf",),
    )
    mxfp8_cfg = inference_config_for_model(
        mxfp8_model,
        accel,
        env_vars={},
        priority=job_pb2.PRIORITY_BAND_INTERACTIVE,
        api_model=mxfp8_model.name,
        secret_refs=("secret/tasks/users/me/hf",),
    )

    with contextlib.ExitStack() as stack:
        print("Booting posgate128 BF16 reference (16xGB200) and MXFP8+DSpark k=4 candidate (8xGB200) in parallel...", flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_bf16 = pool.submit(stack.enter_context, remote_inference(bf16_cfg))
            f_mxfp8 = pool.submit(stack.enter_context, remote_inference(mxfp8_cfg))
            bf16_sess = f_bf16.result()
            mxfp8_sess = f_mxfp8.result()

        ref_url = bf16_sess.model.endpoint.base_url.removesuffix("/v1")
        cand_url = mxfp8_sess.model.endpoint.base_url.removesuffix("/v1")
        ref_id = bf16_sess.model.endpoint.model
        cand_id = mxfp8_sess.model.endpoint.model
        assert ref_id == "mochi-sft2-step404731-posgate128-bf16", f"Unexpected ref_id={ref_id!r}"
        assert cand_id == "mochi-sft2-step404731-posgate128-mxfp8", f"Unexpected cand_id={cand_id!r}"
        print(f"READY: BF16={ref_url} ({ref_id}), MXFP8={cand_url} ({cand_id})", flush=True)

        print("Collecting Arm D 12-prompt FIXED_PROMPTS + 4 long-context (>300 tok, pos_gate=1.0) outputs...", flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_ref = pool.submit(collect_server_outputs, ref_url, model_name=ref_id, greedy_max_tokens=64)
            f_cand = pool.submit(collect_server_outputs, cand_url, model_name=cand_id, greedy_max_tokens=64)
            ref_out = f_ref.result()
            cand_out = f_cand.result()

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_lref = pool.submit(_collect_custom, ref_url, LONG_PROMPTS, ref_id, 64)
            f_lcand = pool.submit(_collect_custom, cand_url, LONG_PROMPTS, cand_id, 64)
            lref_out = f_lref.result()
            lcand_out = f_lcand.result()

        report = compare_outputs(ref_out, cand_out)
        report.update(_compute_topk_tv(ref_out, cand_out))
        long_report = compare_outputs(lref_out, lcand_out)
        long_report.update(_compute_topk_tv(lref_out, lcand_out))

        print("Measuring DSpark k=4 acceptance rate on posgate128 MXFP8...", flush=True)
        dspark = _measure_dspark_acceptance(cand_url, cand_id, getattr(mxfp8_sess, "metrics_url", None))

        full_report = {
            "fixed_prompts_12": report,
            "long_prompts_active_posgate_4": long_report,
            "dspark_acceptance": dspark,
        }
        _write_json(f"{OUT_DIR}/bf16_outputs.json", ref_out)
        _write_json(f"{OUT_DIR}/mxfp8_dspark_outputs.json", cand_out)
        _write_json(f"{OUT_DIR}/bf16_long_outputs.json", lref_out)
        _write_json(f"{OUT_DIR}/mxfp8_long_outputs.json", lcand_out)
        _write_json(f"{OUT_DIR}/parity_and_dspark_report.json", full_report)

        summary = {
            "fixed_prompts_12": {k: v for k, v in report.items() if k != "per_prompt"},
            "long_prompts_active_posgate_4": {k: v for k, v in long_report.items() if k != "per_prompt"},
            "dspark_acceptance": dspark,
        }
        print("=== POSGATE128 MXFP8+DSPARK PARITY SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
