# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Unified production BF16 vLLM suite runner for #203 / DIRECTIVE-1229-1000 (#208 items 2, 3, 4, 6, 7).

Spins up ONE production 4x GB200x4 (16x GB200, TP1/DP16/EP16, FULL_AND_PIECEWISE CUDA graphs ON,
never eager) vLLM server on cw-us-east-08a via Marin's inference_config_for_model + prepare_inference
+ serve_inference, optionally activating a zero-copy CUDA-graph-safe hook in mochi_loop_hook.py via
served_model_name, executes the requested suite against the live endpoint, captures throughput /
latency / memory telemetry, writes detailed outputs + summary JSON to S3, and shuts down cleanly.

Supported modes:
  - copy_suite (Item 3): 400-prompt deterministic legitimate-copy protection suite
  - decoding_controls (Item 2a/2b & Item 6): release / T-variants / fixed-budget B + reserve R
  - branch_replay (Item 4): exact prefix token-ID replay (prevention vs. escape + copy prefixes)
  - loop_panel (Item 7): >=2,000 fresh prompts x 3 temperatures with top-k logprobs & 3-detector mining
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import rigging.filesystem.factory as fs_factory
from iris.cli.connect import open_iris_client
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobCategory, ResourceSpec
from iris.runtime import iris_ctx
from iris.rpc import job_pb2
from marin.evaluation.eval_env import EVAL_ENV_KEYS, EVAL_RUNTIME_ENV_KEYS, env_vars_from_keys
from marin.evaluation.model_config import load_model_config
from marin.evaluation.runner import inference_config_for_model
from marin.inference.client import prepare_inference, serve_inference
from rigging.config_discovery import find_project_root
from rigging.filesystem.coreweave import configure_coreweave_s3
from rigging.secrets import SecretBehavior

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detectors_3way import run_all_detectors
from item3_copy_suite import FAMILIES, build_suite, score_response
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer

DEFAULT_MODEL_YAML = Path(__file__).resolve().parent.parent / "configs" / "Mochi-SFT2-step404731.yaml"
DEFAULT_ISSUE_URL = "https://github.com/marin-community/marin-logbooks/issues/203"
NATIVE_THINK_CLOSE = "\n</think>\n\n"


@dataclass(frozen=True)
class SuiteSpec:
    mode: str
    arm_name: str
    served_model_name: str
    checkpoint_s3: str
    out_s3: str
    model_yaml: str
    concurrency: int = 64
    seed: int = 20261229
    pairs_per_family: int = 40
    max_tokens: int = 4096
    reserve_tokens: int = 512
    cells: tuple[str, ...] = ("release",)
    prompts_s3: str | None = None
    temperatures: tuple[float, ...] = (0.1, 0.3, 0.6)
    capture_logprobs: bool = False
    top_logprobs: int = 16


def _extract_final_after_think(text: str) -> str:
    for delim in ("</think>", "</thought>", "<|end_of_thought|>"):
        if delim in text:
            return text.rsplit(delim, 1)[-1].strip()
    return text.strip()


def _parse_vllm_metrics(metrics_text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in metrics_text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        k = parts[0].split("{", 1)[0]
        if any(
            sub in k
            for sub in (
                "generation_tokens_total",
                "prompt_tokens_total",
                "kv_cache_usage",
                "gpu_cache_usage",
                "num_requests_running",
                "e2e_request_latency",
                "time_per_output_token",
            )
        ):
            try:
                out[k] = out.get(k, 0.0) + float(parts[-1])
            except ValueError:
                pass
    return out


async def _fetch_metrics(http: aiohttp.ClientSession, base_url: str) -> dict[str, float]:
    try:
        m_url = base_url.replace("/v1", "") + "/metrics"
        async with http.get(m_url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status == 200:
                return _parse_vllm_metrics(await resp.text())
    except Exception:
        pass
    return {}


async def _chat_one(
    http: aiohttp.ClientSession,
    base_url: str,
    model_name: str,
    prompt: str,
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p if temperature > 0 else 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if extra_body:
        payload.update(extra_body)
    t0 = time.monotonic()
    for attempt in range(4):
        try:
            async with http.post(
                f"{base_url}/chat/completions",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=3600),
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(f"HTTP {resp.status}: {body[:300]}")
                data = await resp.json()
                ch = data["choices"][0]
                msg = ch.get("message", {})
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                content = msg.get("content") or ""
                full_text = f"<think>{reasoning}</think>\n\n{content}" if reasoning else content
                usage = data.get("usage") or {}
                return {
                    "ok": True,
                    "reasoning": reasoning,
                    "content": content,
                    "full_text": full_text,
                    "finish_reason": ch.get("finish_reason", "unknown"),
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "latency_sec": round(time.monotonic() - t0, 3),
                    "logprobs": ch.get("logprobs"),
                }
        except Exception as e:
            if attempt == 3:
                return {"ok": False, "error": str(e)[:300], "latency_sec": round(time.monotonic() - t0, 3)}
            await asyncio.sleep(2.0 * (attempt + 1))
    return {"ok": False, "error": "unreachable"}


async def _chat_with_reserve(
    http: aiohttp.ClientSession,
    base_url: str,
    model_name: str,
    prompt: str,
    *,
    temperature: float,
    top_p: float,
    total_budget: int,
    reserve_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Fixed budget B with reserved answer allowance R inside B (native template forced closure)."""
    b1 = max(64, total_budget - reserve_tokens)
    r1 = await _chat_one(
        http,
        base_url,
        model_name,
        prompt,
        temperature=temperature,
        top_p=top_p,
        max_tokens=b1,
        seed=seed,
    )
    if not r1.get("ok"):
        return {**r1, "forced_closure": False}

    # If model already finished cleanly or already emitted answer content, leave natural answer alone!
    if r1["finish_reason"] != "length" or (r1["content"] or "").strip():
        return {**r1, "forced_closure": False}

    # Reasoning is still open at B - R: close it with native template and allow up to R answer tokens
    open_reasoning = r1["reasoning"] or r1["full_text"]
    closed_prefix = f"<think>{open_reasoning}{NATIVE_THINK_CLOSE}"
    payload = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": closed_prefix},
        ],
        "temperature": temperature,
        "top_p": top_p if temperature > 0 else 1.0,
        "max_tokens": reserve_tokens,
        "seed": seed,
        "continue_final_message": True,
        "add_generation_prompt": False,
    }
    t0 = time.monotonic()
    for attempt in range(4):
        try:
            async with http.post(
                f"{base_url}/chat/completions",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=1200),
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(f"HTTP {resp.status}: {body[:300]}")
                data = await resp.json()
                ch = data["choices"][0]
                msg = ch.get("message", {})
                ans = msg.get("content") or ""
                usage = data.get("usage") or {}
                c2 = int(usage.get("completion_tokens", 0))
                return {
                    "ok": True,
                    "forced_closure": True,
                    "reasoning": open_reasoning,
                    "content": ans,
                    "full_text": closed_prefix + ans,
                    "finish_reason": ch.get("finish_reason", "unknown"),
                    "prompt_tokens": r1["prompt_tokens"],
                    "completion_tokens": r1["completion_tokens"] + c2,
                    "stage1_tokens": r1["completion_tokens"],
                    "stage2_tokens": c2,
                    "latency_sec": round(r1["latency_sec"] + (time.monotonic() - t0), 3),
                }
        except Exception as e:
            if attempt == 3:
                return {**r1, "forced_closure": True, "closure_error": str(e)[:200]}
            await asyncio.sleep(2.0 * (attempt + 1))
    return {**r1, "forced_closure": True}


async def _complete_token_ids(
    http: aiohttp.ClientSession,
    base_url: str,
    model_name: str,
    prefix_token_ids: list[int],
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Raw /v1/completions continuation from exact prefix token IDs (rebuilds KV cache on arm)."""
    payload = {
        "model": model_name,
        "prompt": prefix_token_ids,
        "temperature": temperature,
        "top_p": top_p if temperature > 0 else 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    t0 = time.monotonic()
    for attempt in range(4):
        try:
            async with http.post(
                f"{base_url}/completions",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=3600),
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(f"HTTP {resp.status}: {body[:300]}")
                data = await resp.json()
                ch = data["choices"][0]
                usage = data.get("usage") or {}
                return {
                    "ok": True,
                    "text": ch.get("text") or "",
                    "finish_reason": ch.get("finish_reason", "unknown"),
                    "prompt_tokens": int(usage.get("prompt_tokens", len(prefix_token_ids))),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "latency_sec": round(time.monotonic() - t0, 3),
                }
        except Exception as e:
            if attempt == 3:
                return {"ok": False, "error": str(e)[:300], "latency_sec": round(time.monotonic() - t0, 3)}
            await asyncio.sleep(2.0 * (attempt + 1))
    return {"ok": False, "error": "unreachable"}


def _score_single_answer_item(item: dict[str, Any], content: str, full_text: str) -> bool:
    """Deterministic scorer for GPQA-Diamond MCQ and exact-answer dev/fresh panels."""
    kind = item.get("kind", "gpqa")
    gold = str(item.get("gold") or "").strip()
    ans_text = content.strip() or _extract_final_after_think(full_text)
    if kind == "gpqa":
        gold_l = re.sub(r"[^A-D]", "", gold.upper())[:1]
        for pat in (
            r"(?i)ANSWER\s*:\s*\(?([A-D])\)?\b",
            r"(?i)final\s+answer\s*(?:is|:)\s*\*?\*?\(?([A-D])\)?\*?\*?\b",
            r"\\boxed\{\s*(?:\\text\{)?\(?([A-D])\)?\}?\s*\}",
            r"(?i)the\s+correct\s+(?:answer|option|choice)\s+is\s*\*?\*?\(?([A-D])\)?\*?\*?\b",
            r"(?m)^\s*\*?\*?\(?([A-D])\)?\*?\*?\.?\s*$",
        ):
            ms = list(re.finditer(pat, ans_text))
            if ms:
                return ms[-1].group(1).upper() == gold_l
        return False
    if kind == "exact_boxed":
        ms = list(re.finditer(r"\\boxed\{([^}]+)\}", ans_text))
        pred = ms[-1].group(1).strip() if ms else ans_text.splitlines()[-1].strip() if ans_text else ""
        return re.sub(r"\s+", "", pred).lower() == re.sub(r"\s+", "", gold).lower()
    if kind == "copy_suite":
        return bool(score_response(item, full_text)["passed"])
    return False


async def _run_suite_async(spec: SuiteSpec, base_url: str) -> dict[str, Any]:
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/suite_tok"))
    sem = asyncio.Semaphore(spec.concurrency)
    conn = aiohttp.TCPConnector(limit=spec.concurrency + 16)
    t_start = time.monotonic()

    async with aiohttp.ClientSession(connector=conn) as http:
        m_before = await _fetch_metrics(http, base_url)

        if spec.mode == "copy_suite":
            items = build_suite(seed=spec.seed, pairs_per_family=spec.pairs_per_family)
            done = 0

            async def _do_copy(it: dict[str, Any]) -> dict[str, Any]:
                nonlocal done
                async with sem:
                    res = await _chat_one(
                        http,
                        base_url,
                        spec.served_model_name,
                        it["prompt"],
                        temperature=0.6,
                        top_p=0.95,
                        max_tokens=spec.max_tokens,
                        seed=spec.seed,
                    )
                done += 1
                if done % 50 == 0 or done == len(items):
                    print(f"[copy_suite] {spec.arm_name}: {done}/{len(items)} ({time.monotonic() - t_start:.1f}s)", flush=True)
                full_t = res.get("full_text", "")
                sc = score_response(it, full_t) if res.get("ok") else {"passed": False, "reason": "api_err", "completeness": 0.0}
                resp_ids = tok.encode(full_t, add_special_tokens=False) if full_t else []
                det = run_all_detectors(resp_ids, full_t)
                return {
                    "id": it["id"],
                    "family": it["family"],
                    "mode": it["mode"],
                    "dist_bucket": it["dist_bucket"],
                    "passed": sc["passed"],
                    "reason": sc["reason"],
                    "completeness": sc["completeness"],
                    "finish_reason": res.get("finish_reason"),
                    "completion_tokens": res.get("completion_tokens", 0),
                    "prompt_tokens": res.get("prompt_tokens", 0),
                    "latency_sec": res.get("latency_sec", 0.0),
                    "exact_198_hit": det["exact_198"]["hit"],
                    "exact_198_period": det["exact_198"]["period"],
                    "jais_hit": det["jais_4copy_char"]["hit"],
                }

            rows = await asyncio.gather(*(_do_copy(it) for it in items))
            wall = time.monotonic() - t_start
            m_after = await _fetch_metrics(http, base_url)
            tot_gen = sum(r["completion_tokens"] for r in rows)
            lats = sorted(r["latency_sec"] for r in rows if r["latency_sec"] > 0)

            by_fam: dict[str, Any] = {}
            for fam in FAMILIES:
                sub = [r for r in rows if r["family"] == fam]
                c_sub = [r for r in sub if r["mode"] == "copy_req"]
                p_sub = [r for r in sub if r["mode"] == "progress_req"]
                by_fam[fam] = {
                    "n": len(sub),
                    "pass_rate": round(float(np.mean([r["passed"] for r in sub])), 4),
                    "copy_req_pass": round(float(np.mean([r["passed"] for r in c_sub])), 4),
                    "progress_req_pass": round(float(np.mean([r["passed"] for r in p_sub])), 4),
                    "mean_completeness": round(float(np.mean([r["completeness"] for r in sub])), 4),
                    "length_stop_rate": round(float(np.mean([r["finish_reason"] == "length" for r in sub])), 4),
                }
            by_dist: dict[str, Any] = {}
            for db in sorted({r["dist_bucket"] for r in rows}):
                sub = [r for r in rows if r["dist_bucket"] == db]
                c_sub = [r for r in sub if r["mode"] == "copy_req"]
                by_dist[db] = {
                    "n": len(sub),
                    "overall_pass": round(float(np.mean([r["passed"] for r in sub])), 4),
                    "copy_req_pass": round(float(np.mean([r["passed"] for r in c_sub])), 4),
                }
            summary = {
                "mode": "copy_suite",
                "arm_name": spec.arm_name,
                "served_model_name": spec.served_model_name,
                "seed": spec.seed,
                "n_items": len(rows),
                "overall_pass": round(float(np.mean([r["passed"] for r in rows])), 4),
                "copy_req_pass": round(float(np.mean([r["passed"] for r in rows if r["mode"] == "copy_req"])), 4),
                "progress_req_pass": round(float(np.mean([r["passed"] for r in rows if r["mode"] == "progress_req"])), 4),
                "mean_completeness": round(float(np.mean([r["completeness"] for r in rows])), 4),
                "length_stop_rate": round(float(np.mean([r["finish_reason"] == "length" for r in rows])), 4),
                "exact_198_rate": round(float(np.mean([r["exact_198_hit"] for r in rows])), 4),
                "wall_sec": round(wall, 1),
                "total_completion_tokens": tot_gen,
                "aggregate_tok_per_sec": round(tot_gen / max(1e-3, wall), 1),
                "latency_p50_sec": round(float(np.median(lats)), 2) if lats else None,
                "latency_p95_sec": round(float(np.percentile(lats, 95)), 2) if lats else None,
                "by_family": by_fam,
                "by_dist_bucket": by_dist,
                "metrics_delta": {k: round(m_after.get(k, 0.0) - m_before.get(k, 0.0), 3) for k in m_after},
            }
            return {"summary": summary, "rows": rows}

        elif spec.mode == "decoding_controls":
            assert spec.prompts_s3, "--prompts-s3 required for decoding_controls"
            pfs, pp = fs_factory.url_to_fs(spec.prompts_s3)
            with pfs.open(pp, "rb") as f:
                raw = f.read()
            txt = gzip.decompress(raw).decode("utf-8") if spec.prompts_s3.endswith(".gz") else raw.decode("utf-8")
            prompts = [json.loads(line) for line in txt.splitlines() if line.strip()]

            cell_configs = {
                "release": {"temperature": 1.0, "top_p": 0.95, "reserve": False},
                "temp06": {"temperature": 0.6, "top_p": 0.95, "reserve": False},
                "temp07_p09": {"temperature": 0.7, "top_p": 0.90, "reserve": False},
                "greedy": {"temperature": 0.0, "top_p": 1.0, "reserve": False},
                "reserve": {"temperature": 1.0, "top_p": 0.95, "reserve": True},
                "reserve_t06": {"temperature": 0.6, "top_p": 0.95, "reserve": True},
            }

            all_cell_summaries: dict[str, Any] = {}
            all_rows: list[dict[str, Any]] = []
            for cname in spec.cells:
                cc = cell_configs[cname]
                tc0 = time.monotonic()
                done = 0

                async def _do_dec(it: dict[str, Any]) -> dict[str, Any]:
                    nonlocal done
                    async with sem:
                        if cc["reserve"]:
                            res = await _chat_with_reserve(
                                http,
                                base_url,
                                spec.served_model_name,
                                it["prompt"],
                                temperature=cc["temperature"],
                                top_p=cc["top_p"],
                                total_budget=spec.max_tokens,
                                reserve_tokens=spec.reserve_tokens,
                                seed=spec.seed,
                            )
                        else:
                            res = await _chat_one(
                                http,
                                base_url,
                                spec.served_model_name,
                                it["prompt"],
                                temperature=cc["temperature"],
                                top_p=cc["top_p"],
                                max_tokens=spec.max_tokens,
                                seed=spec.seed,
                            )
                    done += 1
                    if done % 40 == 0 or done == len(prompts):
                        print(f"[decoding:{cname}] {spec.arm_name}: {done}/{len(prompts)} ({time.monotonic() - tc0:.1f}s)", flush=True)
                    full_t = res.get("full_text", "")
                    resp_ids = tok.encode(full_t, add_special_tokens=False) if full_t else []
                    det = run_all_detectors(resp_ids, full_t)
                    passed = _score_single_answer_item(it, res.get("content", ""), full_t) if res.get("ok") else False
                    e198 = det["exact_198"]
                    is_len = res.get("finish_reason") == "length"
                    escaped = bool(e198["hit"] and not is_len)
                    toks_after = (len(resp_ids) - int(e198["onset"])) if (e198["hit"] and e198["onset"] is not None) else 0
                    return {
                        "cell": cname,
                        "id": it["id"],
                        "benchmark": it.get("benchmark", "unknown"),
                        "passed": passed,
                        "forced_closure": bool(res.get("forced_closure", False)),
                        "finish_reason": res.get("finish_reason"),
                        "is_length_stop": is_len,
                        "completion_tokens": res.get("completion_tokens", 0),
                        "exact_198_hit": bool(e198["hit"]),
                        "exact_198_onset": e198["onset"],
                        "exact_198_period": e198["period"],
                        "escaped_after_repeat": escaped,
                        "tokens_after_onset": toks_after,
                        "skyrl_8_hit": bool(det["skyrl_suffix_8"]["hit"]),
                        "jais_hit": bool(det["jais_4copy_char"]["hit"]),
                        "latency_sec": res.get("latency_sec", 0.0),
                    }

                crows = await asyncio.gather(*(_do_dec(it) for it in prompts))
                all_rows.extend(crows)
                wall_c = time.monotonic() - tc0
                tot_c_tok = sum(r["completion_tokens"] for r in crows)
                rep_rows = [r for r in crows if r["exact_198_hit"]]
                all_cell_summaries[cname] = {
                    "n": len(crows),
                    "pass_rate": round(float(np.mean([r["passed"] for r in crows])), 4),
                    "forced_closure_rate": round(float(np.mean([r["forced_closure"] for r in crows])), 4),
                    "exact_198_rate": round(float(np.mean([r["exact_198_hit"] for r in crows])), 4),
                    "runaway_len_or_sky8_rate": round(float(np.mean([r["exact_198_hit"] and (r["is_length_stop"] or r["skyrl_8_hit"]) for r in crows])), 4),
                    "length_stop_rate": round(float(np.mean([r["is_length_stop"] for r in crows])), 4),
                    "escape_rate_among_repeats": round(float(np.mean([r["escaped_after_repeat"] for r in rep_rows])), 4) if rep_rows else None,
                    "mean_tokens": round(float(np.mean([r["completion_tokens"] for r in crows])), 1),
                    "total_tokens": tot_c_tok,
                    "wall_sec": round(wall_c, 1),
                    "aggregate_tok_per_sec": round(tot_c_tok / max(1e-3, wall_c), 1),
                }
            return {
                "summary": {
                    "mode": "decoding_controls",
                    "arm_name": spec.arm_name,
                    "checkpoint_s3": spec.checkpoint_s3,
                    "total_budget_B": spec.max_tokens,
                    "reserve_R": spec.reserve_tokens,
                    "cells": all_cell_summaries,
                },
                "rows": all_rows,
            }

        elif spec.mode == "branch_replay":
            assert spec.prompts_s3, "--prompts-s3 required for branch_replay"
            pfs, pp = fs_factory.url_to_fs(spec.prompts_s3)
            with pfs.open(pp, "rb") as f:
                raw = f.read()
            txt = gzip.decompress(raw).decode("utf-8") if spec.prompts_s3.endswith(".gz") else raw.decode("utf-8")
            prefixes = [json.loads(line) for line in txt.splitlines() if line.strip()]
            done = 0

            async def _do_br(it: dict[str, Any]) -> dict[str, Any]:
                nonlocal done
                async with sem:
                    res = await _complete_token_ids(
                        http,
                        base_url,
                        spec.served_model_name,
                        it["prefix_token_ids"],
                        temperature=0.6,
                        top_p=0.95,
                        max_tokens=int(it.get("remaining_budget", spec.max_tokens)),
                        seed=spec.seed,
                    )
                done += 1
                if done % 30 == 0 or done == len(prefixes):
                    print(f"[branch_replay] {spec.arm_name}: {done}/{len(prefixes)} ({time.monotonic() - t_start:.1f}s)", flush=True)
                cont_t = res.get("text", "")
                cont_ids = tok.encode(cont_t, add_special_tokens=False) if cont_t else []
                det = run_all_detectors(cont_ids, cont_t)
                full_t = it.get("prefix_resp_text", "") + cont_t
                passed = _score_single_answer_item(it, _extract_final_after_think(full_t), full_t) if res.get("ok") else False
                is_len = res.get("finish_reason") == "length"
                # Prevention: no exact repeat started in continuation; Escape: stopped cleanly AND passed!
                return {
                    "id": it["id"],
                    "branch_type": it["branch_type"],  # "prevention" | "escape" | "copy_prefix"
                    "benchmark": it.get("benchmark", "unknown"),
                    "passed": passed,
                    "finish_reason": res.get("finish_reason"),
                    "is_length_stop": is_len,
                    "completion_tokens": res.get("completion_tokens", 0),
                    "cont_exact_198_hit": bool(det["exact_198"]["hit"]),
                    "cont_exact_198_period": det["exact_198"]["period"],
                    "cont_skyrl_8_hit": bool(det["skyrl_suffix_8"]["hit"]),
                    "prevented": bool(not det["exact_198"]["hit"] and not is_len),
                    "escaped_clean_and_correct": bool(not is_len and passed),
                }

            rows = await asyncio.gather(*(_do_br(it) for it in prefixes))
            by_bt: dict[str, Any] = {}
            for bt in sorted({r["branch_type"] for r in rows}):
                sub = [r for r in rows if r["branch_type"] == bt]
                by_bt[bt] = {
                    "n": len(sub),
                    "pass_rate": round(float(np.mean([r["passed"] for r in sub])), 4),
                    "prevented_rate": round(float(np.mean([r["prevented"] for r in sub])), 4),
                    "escaped_clean_and_correct": round(float(np.mean([r["escaped_clean_and_correct"] for r in sub])), 4),
                    "cont_exact_198_rate": round(float(np.mean([r["cont_exact_198_hit"] for r in sub])), 4),
                    "length_stop_rate": round(float(np.mean([r["is_length_stop"] for r in sub])), 4),
                    "mean_cont_tokens": round(float(np.mean([r["completion_tokens"] for r in sub])), 1),
                }
            return {
                "summary": {
                    "mode": "branch_replay",
                    "arm_name": spec.arm_name,
                    "wall_sec": round(time.monotonic() - t_start, 1),
                    "by_branch_type": by_bt,
                },
                "rows": rows,
            }

        elif spec.mode == "loop_panel":
            assert spec.prompts_s3, "--prompts-s3 required for loop_panel"
            pfs, pp = fs_factory.url_to_fs(spec.prompts_s3)
            with pfs.open(pp, "rb") as f:
                raw = f.read()
            txt = gzip.decompress(raw).decode("utf-8") if spec.prompts_s3.endswith(".gz") else raw.decode("utf-8")
            prompts = [json.loads(line) for line in txt.splitlines() if line.strip()]

            rows: list[dict[str, Any]] = []
            mined_onsets: list[dict[str, Any]] = []
            for temp in spec.temperatures:
                done = 0
                tt0 = time.monotonic()

                async def _do_lp(it: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
                    nonlocal done
                    extra = (
                        {"logprobs": True, "top_logprobs": spec.top_logprobs, "return_tokens_as_token_ids": True}
                        if spec.capture_logprobs
                        else None
                    )
                    async with sem:
                        res = await _chat_one(
                            http,
                            base_url,
                            spec.served_model_name,
                            it["prompt"],
                            temperature=temp,
                            top_p=0.95,
                            max_tokens=spec.max_tokens,
                            seed=spec.seed,
                            extra_body=extra,
                        )
                    done += 1
                    if done % 100 == 0 or done == len(prompts):
                        print(f"[loop_panel T={temp}] {spec.arm_name}: {done}/{len(prompts)} ({time.monotonic() - tt0:.1f}s)", flush=True)
                    full_t = res.get("full_text", "")
                    resp_ids = tok.encode(full_t, add_special_tokens=False) if full_t else []
                    det = run_all_detectors(resp_ids, full_t)
                    row = {
                        "id": it["id"],
                        "source": it.get("source", "unknown"),
                        "temperature": temp,
                        "finish_reason": res.get("finish_reason"),
                        "completion_tokens": res.get("completion_tokens", len(resp_ids)),
                        "skyrl_8_hit": det["skyrl_suffix_8"]["hit"],
                        "skyrl_4_hit": det["skyrl_suffix_4"]["hit"],
                        "exact_198_hit": det["exact_198"]["hit"],
                        "exact_198_onset": det["exact_198"]["onset"],
                        "exact_198_period": det["exact_198"]["period"],
                        "jais_hit": det["jais_4copy_char"]["hit"],
                        "jais_period_chars": det["jais_4copy_char"]["period"],
                    }
                    mined = None
                    if det["exact_198"]["hit"] or det["skyrl_suffix_8"]["hit"] or det["jais_4copy_char"]["hit"]:
                        mined = {
                            **row,
                            "prompt": it["prompt"],
                            "response_token_ids": resp_ids,
                            "detectors": det,
                        }
                        # Keep compact top-k logprobs around onset boundary (onset - 32 .. onset + 64) for FTPO!
                        lp_obj = res.get("logprobs")
                        if isinstance(lp_obj, dict) and isinstance(lp_obj.get("content"), list):
                            onset_i = det["exact_198"]["onset"] or det["skyrl_suffix_8"]["onset"] or 0
                            lo = max(0, int(onset_i) - 32)
                            hi = min(len(lp_obj["content"]), int(onset_i) + 64)
                            mined["onset_window_logprobs_offset"] = lo
                            mined["onset_window_logprobs"] = lp_obj["content"][lo:hi]
                    return row, mined

                res_pairs = await asyncio.gather(*(_do_lp(it) for it in prompts))
                for r, m in res_pairs:
                    rows.append(r)
                    if m is not None:
                        mined_onsets.append(m)

            tot_toks = sum(r["completion_tokens"] for r in rows)
            per_temp: dict[str, Any] = {}
            for temp in spec.temperatures:
                sub = [r for r in rows if r["temperature"] == temp]
                tt = sum(r["completion_tokens"] for r in sub)
                pb = Counter()
                for r in sub:
                    if not r["exact_198_hit"]:
                        continue
                    p = r["exact_198_period"] or 0
                    if p <= 64:
                        pb["le_64"] += 1
                    elif p <= 512:
                        pb["65_512"] += 1
                    elif p <= 2048:
                        pb["513_2048"] += 1
                    else:
                        pb["gt_2048"] += 1
                per_temp[str(temp)] = {
                    "n": len(sub),
                    "total_tokens": tt,
                    "skyrl_8_rate": round(float(np.mean([r["skyrl_8_hit"] for r in sub])), 4),
                    "skyrl_8_per_Mtok": round(1e6 * sum(r["skyrl_8_hit"] for r in sub) / max(1, tt), 2),
                    "exact_198_rate": round(float(np.mean([r["exact_198_hit"] for r in sub])), 4),
                    "exact_198_per_Mtok": round(1e6 * sum(r["exact_198_hit"] for r in sub) / max(1, tt), 2),
                    "jais_4copy_rate": round(float(np.mean([r["jais_hit"] for r in sub])), 4),
                    "jais_4copy_per_Mtok": round(1e6 * sum(r["jais_hit"] for r in sub) / max(1, tt), 2),
                    "length_stop_rate": round(float(np.mean([r["finish_reason"] == "length" for r in sub])), 4),
                    "period_buckets_exact_198": dict(pb),
                }
            summary = {
                "mode": "loop_panel",
                "arm_name": spec.arm_name,
                "n_generations": len(rows),
                "total_tokens": tot_toks,
                "mined_onset_count": len(mined_onsets),
                "wall_sec": round(time.monotonic() - t_start, 1),
                "per_temperature": per_temp,
            }
            return {"summary": summary, "rows": rows, "mined_onsets": mined_onsets}

        raise ValueError(f"Unknown mode: {spec.mode}")


def _remote_entry(spec: SuiteSpec) -> None:
    configure_coreweave_s3()
    base_model = load_model_config(Path(spec.model_yaml))
    model = replace(base_model, name=spec.served_model_name, location=spec.checkpoint_s3.rstrip("/"))
    runtime_env = env_vars_from_keys(EVAL_RUNTIME_ENV_KEYS)
    cfg = inference_config_for_model(
        model,
        accelerator=None,
        env_vars=runtime_env,
        priority=job_pb2.PRIORITY_BAND_BATCH,
        instances=1,
        request_timeout_seconds=7200,
    )
    prepared = prepare_inference(cfg)
    with serve_inference(prepared) as session:
        addr = iris_ctx().client.resolve_endpoint(session.endpoint_name).rstrip("/")
        base_url = f"http://{addr}/v1" if not addr.startswith("http") else f"{addr}/v1"
        print(f"[run_custom_suite] Serving {spec.served_model_name} at {base_url}", flush=True)
        result = asyncio.run(_run_suite_async(spec, base_url))

    ofs, op = fs_factory.url_to_fs(spec.out_s3)
    sum_bytes = json.dumps(result["summary"], indent=2).encode("utf-8")
    with ofs.open(op, "wb") as f:
        f.write(sum_bytes)
    rows_path = op.replace(".json", "_rows.jsonl.gz")
    with ofs.open(rows_path, "wb") as f:
        f.write(gzip.compress("\n".join(json.dumps(r) for r in result["rows"]).encode("utf-8")))
    if "mined_onsets" in result and result["mined_onsets"]:
        mined_path = op.replace(".json", "_mined_onsets.jsonl.gz")
        with ofs.open(mined_path, "wb") as f:
            f.write(gzip.compress("\n".join(json.dumps(r) for r in result["mined_onsets"]).encode("utf-8")))
    print("CUSTOM_SUITE_SUMMARY_BEGIN")
    print(sum_bytes.decode("utf-8"))
    print("CUSTOM_SUITE_SUMMARY_END")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--mode", required=True, choices=("copy_suite", "decoding_controls", "branch_replay", "loop_panel"))
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--checkpoint-s3", required=True)
    parser.add_argument("--out-s3", required=True)
    parser.add_argument("--model-yaml", default=str(DEFAULT_MODEL_YAML))
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--pairs-per-family", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--reserve-tokens", type=int, default=512)
    parser.add_argument("--cells", default="release")
    parser.add_argument("--prompts-s3", default=None)
    parser.add_argument("--temperatures", default="0.1,0.3,0.6")
    parser.add_argument("--capture-logprobs", action="store_true")
    parser.add_argument("--description", default=None)
    args = parser.parse_args()

    if not args.job_name.startswith("loopv2-"):
        raise ValueError(f"Job name must start with loopv2-, got {args.job_name!r}")

    spec = SuiteSpec(
        mode=args.mode,
        arm_name=args.arm_name,
        served_model_name=args.served_model_name,
        checkpoint_s3=args.checkpoint_s3,
        out_s3=args.out_s3,
        model_yaml=str(Path(args.model_yaml).relative_to(find_project_root())) if Path(args.model_yaml).is_absolute() else args.model_yaml,
        concurrency=args.concurrency,
        seed=args.seed,
        pairs_per_family=args.pairs_per_family,
        max_tokens=args.max_tokens,
        reserve_tokens=args.reserve_tokens,
        cells=tuple(x.strip() for x in args.cells.split(",") if x.strip()),
        prompts_s3=args.prompts_s3,
        temperatures=tuple(float(x.strip()) for x in args.temperatures.split(",") if x.strip()),
        capture_logprobs=args.capture_logprobs,
    )
    launch_env = env_vars_from_keys(EVAL_ENV_KEYS)
    launch_env.pop("MARIN_PREFIX", None)
    constraints = [Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value="cw-us-east-08a")]
    desc = args.description or f"#203 {args.mode} ({args.arm_name}, {args.served_model_name})"

    with open_iris_client(cluster_name="marin", workspace=find_project_root()) as client:
        job = client.submit(
            entrypoint=Entrypoint.from_callable(_remote_entry, spec),
            name=args.job_name,
            resources=ResourceSpec(cpu=4.0, memory="16g", disk="32g"),
            environment=EnvironmentSpec(
                env_vars=launch_env,
                secrets={},
                secret_behavior=SecretBehavior.ISOLATE,
                secret_refs=(),
            ),
            constraints=constraints,
            max_retries_failure=0,
            priority_band=job_pb2.PRIORITY_BAND_BATCH,
            tags=job_pb2.JobTags(category=JobCategory.EVALUATION, gh_issue=DEFAULT_ISSUE_URL),
            description=desc,
        )
        print(f"Submitted Iris job: {job.job_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
