# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""COORD-1800 (#202) Item 2: Test zero-shot transfer of #203 H3-orth hook to Mochi BASE checkpoints.

Spins up ONE dedicated 16x GB200 BF16 vLLM server (`TP1/DP16/EP16`, `FULL_AND_PIECEWISE`
CUDA graphs ON, exact #202 `MARIN_CHAT_TEMPLATE` without `enable_thinking`, `max_model_len=262144`)
on `cw-us-east-08a` (`BATCH`), and runs:
  1. Paired MRCR-64 probe (16 stratified items x 4 windows: 32k/65k/128k/256k, exact prompts
     and grading from mochi-lce-redo's completed baseline FineStore archives) -> measures
     paired baseline vs hook `mrcr_accuracy`, `prefix_hit_rate`, `len_stop_rate`,
     `runaway_strict_rate`, `any_loop_rate`, `fake_chat_rate`, and mean completion tokens.
  2. Item-3 Legitimate-Copy Protection Suite (200 prompts = 20 pairs x 5 families spanning
     <500, 1400, 2700, 4800 look-back distances) -> measures `copy_req`, `progress_req`,
     per-family, per-distance, `len_stop_rate`, and loop rate.

Supports both unrepaired base (`--hook-name ""`) and hooked base
(`--hook-name mochi-sft2-armH3-orth-armC-f2v2-L45-L46-urms` or any `mochi-hook-*` .npz under
`s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/`).
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import aiohttp
import numpy as np
import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_attempts import RUN_OBJECT
from evalrecords.rollout_results import SCORED_OUTCOMES, logical_samples, terminal_attempts, upgraded_protocol
from finestore.reader import ReadView
from iris.cli.connect import open_iris_client
from iris.client.client import iris_ctx
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobCategory, ResourceSpec
from iris.rpc import job_pb2
from marin.evaluation.eval_env import EVAL_ENV_KEYS, EVAL_RUNTIME_ENV_KEYS, env_vars_from_keys
from marin.evaluation.hardware import GpuProfile, HardwarePolicy, default_platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import prepare_inference, serve_inference
from rigging.config_discovery import find_project_root
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import SecretBehavior
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE
from taskcompendium.evaluation.spec import EvaluationProtocol
from taskcompendium.importers.evalchemy.scorers.long_context import grade_nonce_similarity

from experiments.evaluation.models import MODEL_CATALOG_DIR
from experiments.marin_tokenizer import marin_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "203-mochi-loop-v2" / "scripts"))
from detectors_3way import run_all_detectors
from item3_copy_suite import FAMILIES, build_suite, score_response
from score_loops import compute_115_cheap_signals
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer

ISSUE_URL = "https://github.com/marin-community/marin-logbooks/issues/202"
TOKENIZER_REVISION = "a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2"
DEFAULT_OUT_PREFIX = "s3://marin-us-east-08a/marin/experiments/loop-sae/coord1800"

CHECKPOINTS: dict[str, dict[str, str | None]] = {
    "pre_lce": {
        "name": "mochi-base-step390251-merged",
        "location": "s3://marin-us-east-02a/marin/exports/mochi/merged/139b752890-cpu-20261118-a1",
        "hf_overrides": '{"max_position_embeddings": 262144, "max_seq_len": 262144}',
    },
    "post_lce": {
        "name": "mochi-base-step393491",
        "location": "s3://marin-us-east-08a/marin/users/benfeuer/mochi-bringup/models/mochi-base-step393491/2026.11.17.1/hf",
        "hf_overrides": None,
    },
}

BASELINE_MRCR_RECORDS: dict[str, dict[str, str]] = {
    "pre_lce": {
        "mrcr-32k": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step390251-merged-mrcr-32k-4f65ecf6533f5b1caec3d48f73bdd794/record.json",
        "mrcr-65k": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step390251-merged-mrcr-65k-a0f97c60a5bc508d9978058d68fda257/record.json",
        "mrcr-128k": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step390251-merged-mrcr-128k-ae5eff83f80e57a5a7e315e385b8a40f/record.json",
        "mrcr-256k": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step390251-merged-mrcr-256k-1b28d569a257504d98256fb6b34e66a4/record.json",
    },
    "post_lce": {
        "mrcr-32k": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-mrcr-32k-693e54e25dab5401b8597569566e7678/record.json",
        "mrcr-65k": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-mrcr-65k-f649091190115684a8778f04ab2beae0/record.json",
        "mrcr-128k": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-mrcr-128k-0f88b7098a2b5b3a9654fea849821f0f/record.json",
        "mrcr-256k": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-mrcr-256k-c697ee9a086054209f392b3338f71030/record.json",
    },
}

BASELINE_RULER_RECORDS: dict[str, str] = {
    "pre_lce": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step390251-merged-ruler-256k-edf8db496c9d5125a40566dd3012e528/record.json",
    "post_lce": "s3://marin-us-east-08a/marin/evals/mochilce-mochi-base-step393491-ruler-256k-858deda2100a55fdad5a9657b1051dce/record.json",
}

_EVAL_HARDWARE = HardwarePolicy(
    utilization=0.85,
    tpu_slices=("v5litepod-4", "v5litepod-8", "v6e-4", "v6e-8", "v5p-8"),
    tpu_family_regions=MappingProxyType(
        {
            "v4": "us-central2",
            "v5e": "us-west4",
            "v6e": "europe-west4",
            "v5p": "us-central1",
        }
    ),
    gpu_preference=("H100", "GB200"),
    gpu_profiles=MappingProxyType(
        {
            "H100": GpuProfile(hbm_gb=80, max_count=8, cluster="cw-us-east-02a"),
            "GB200": GpuProfile(hbm_gb=186, max_count=4, cluster="cw-us-east-08a"),
        }
    ),
)

DIST_GROUP_MAP = {
    "short_lt500": "lt_2048",
    "mid_local_1400": "lt_2048",
    "cross_sw_2700": "2048_4096",
    "long_global_4800": "gt_4096",
}

FAKE_CHAT_RE = re.compile(r"\n\s*(User|Human|Assistant|Question|Q)\s*:")
PREPEND_RE = re.compile(r"Prepend your response with\s+([A-Za-z0-9_\-]+)")


def _strip_default_chat_template_kwargs(args: tuple[str, ...]) -> tuple[str, ...]:
    out: list[str] = []
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg == "--default-chat-template-kwargs":
            skip_next = True
            continue
        if arg.startswith("--default-chat-template-kwargs="):
            continue
        out.append(arg)
    return tuple(out)


@dataclass(frozen=True)
class ProbeSpec:
    checkpoint: str
    hook_name: str
    run_name: str
    out_s3: str
    mrcr_per_window: int = 16
    ruler_n: int = 64
    copy_pairs_per_family: int = 20
    concurrency: int = 16
    seed: int = 20261229


def _sample_ruler_keys(n_total: int, seed: int) -> list[tuple[str, str]]:
    """Select exact same stratified RULER-256k (dataset, source_row) keys using post_lce archive."""
    rng = random.Random(seed + 17)
    rec = read_record(BASELINE_RULER_RECORDS["post_lce"])
    reader = ReadView(rec.results_path)
    atts = terminal_attempts(
        reader,
        columns=("dataset", "source_row", "trial", "retry", "phase", "outcome", "stop_reason"),
    )
    len_keys = sorted(
        {(a["dataset"], a["source_row"]) for a in atts.values() if a["outcome"] in SCORED_OUTCOMES and a["stop_reason"] == "length"}
    )
    non_keys = sorted(
        {(a["dataset"], a["source_row"]) for a in atts.values() if a["outcome"] in SCORED_OUTCOMES and a["stop_reason"] != "length"}
    )
    n_len = min(len(len_keys), int(round(n_total * 0.75)))
    n_non = min(len(non_keys), n_total - n_len)
    if n_len + n_non < n_total:
        n_len = min(len(len_keys), n_total - n_non)
    picked = sorted(rng.sample(len_keys, n_len) + rng.sample(non_keys, n_non))
    print(f"[coord1800] sampled ruler-256k: {len(picked)} items ({n_len} old_len_stop, {n_non} old_non_len)", flush=True)
    return picked


def _grade_ruler_simple(expected: list[str], metric: str, response: str) -> float:
    if not expected:
        return 0.0
    low = response.lower()
    hits = sum(1.0 for ref in expected if ref.lower() in low)
    if metric == "string_match_part":
        return float(hits > 0)
    return hits / len(expected)


def _load_ruler_probe_items(checkpoint: str, sampled_keys: list[tuple[str, str]], tok: Any) -> list[dict[str, Any]]:
    wanted = set(sampled_keys)
    rpath = BASELINE_RULER_RECORDS[checkpoint]
    rec = read_record(rpath)
    reader = ReadView(rec.results_path)
    run_blob = reader.read_blob(RUN_OBJECT)
    run_obj = json.loads(run_blob) if run_blob else {}
    protocol = EvaluationProtocol.model_validate(upgraded_protocol(run_obj["datasets"][0]["protocol"]))
    sampling = getattr(protocol, "sampling", None)
    max_tok = int(getattr(sampling, "max_tokens", None) or 512)
    temp = float(getattr(sampling, "temperature", 0.0) if getattr(sampling, "temperature", None) is not None else 0.0)
    top_p = float(getattr(sampling, "top_p", 1.0) if getattr(sampling, "top_p", None) is not None else 1.0)
    print(f"[coord1800] {checkpoint} ruler-256k protocol sampling: max_tokens={max_tok} temp={temp} top_p={top_p}", flush=True)

    atts = terminal_attempts(
        reader,
        columns=(
            "dataset",
            "source_row",
            "task_id",
            "trial",
            "retry",
            "phase",
            "outcome",
            "stop_reason",
            "completion_tokens",
            "result_blob",
        ),
    )
    matched_atts: dict[tuple[str, str], dict[str, Any]] = {}
    for a in atts.values():
        if a["outcome"] not in SCORED_OUTCOMES:
            continue
        if (a["dataset"], a["source_row"]) in wanted:
            tkey = (f"{a['dataset']}/{a['trial']}/{a['retry']}", a["task_id"])
            matched_atts[tkey] = a

    sample_map: dict[tuple[str, str], dict[str, Any]] = {}
    for s in logical_samples(reader, columns=("trial_id", "doc_id", "metrics", "grading", "output", "target")):
        tkey = (s["trial_id"], s["doc_id"])
        if tkey in matched_atts:
            sample_map[tkey] = s

    blob_names = [a["result_blob"] for a in matched_atts.values() if a.get("result_blob")]
    blobs: dict[str, bytes] = {}
    for i in range(0, len(blob_names), 8):
        blobs.update(reader.read_blobs(blob_names[i : i + 8]))

    items: list[dict[str, Any]] = []
    for tkey, a in sorted(matched_atts.items()):
        s = sample_map.get(tkey)
        if s is None:
            continue
        raw_obj = json.loads(blobs[a["result_blob"]]) if a.get("result_blob") in blobs else None
        if not isinstance(raw_obj, dict) or not raw_obj.get("conversations"):
            continue
        conv = raw_obj["conversations"][-1]
        msgs = list(conv.get("messages") or [])
        while msgs and msgs[-1].get("role") == "assistant":
            msgs.pop()
        if not msgs:
            continue
        clean_msgs = [{"role": str(m["role"]), "content": str(m.get("content") or "")} for m in msgs]

        detail_raw = (s.get("grading") or {}).get("detail")
        detail_obj = json.loads(detail_raw) if isinstance(detail_raw, str) else detail_raw
        expected: list[str] = []
        metric = "string_match_part" if ("qa_" in str(a["source_row"]).lower()) else "string_match_all"
        if isinstance(detail_obj, dict):
            inner = detail_obj.get("detail") if isinstance(detail_obj.get("detail"), dict) else detail_obj
            if inner.get("metric") in ("string_match_all", "string_match_part"):
                metric = str(inner["metric"])
            exp = inner.get("expected") or inner.get("outputs") or inner.get("references")
            if isinstance(exp, list):
                expected = [str(x) for x in exp if str(x)]
            elif isinstance(exp, str) and exp:
                expected = [exp]
        if not expected:
            tgt = str(s.get("target") or "").strip()
            if tgt.startswith("["):
                try:
                    parsed = json.loads(tgt)
                    if isinstance(parsed, list):
                        expected = [str(x) for x in parsed if str(x)]
                except Exception:
                    pass
            if not expected and tgt:
                expected = [x.strip() for x in tgt.split(",") if x.strip()] if "," in tgt else [tgt]

        base_resp = str(s.get("output") or "")
        base_ids = list(conv.get("response_token_ids") or [])
        if not base_ids and base_resp:
            base_ids = tok.encode(base_resp, add_special_tokens=False)
        base_det = run_all_detectors(base_ids, base_resp)
        base_115 = compute_115_cheap_signals(base_resp, len(base_ids))
        base_len = str(a.get("stop_reason") or "") == "length"
        base_runaway = bool(base_det["exact_198"]["hit"] and (base_len or base_115["cheap_strict_115"]))
        obs = dict(s.get("metrics") or {})
        base_score = float(obs.get("accuracy", (s.get("grading") or {}).get("score", 0.0)))
        items.append(
            {
                "dataset": a["dataset"],
                "source_row": a["source_row"],
                "messages": clean_msgs,
                "expected": expected,
                "metric": metric,
                "max_tokens": max_tok,
                "temperature": temp,
                "top_p": top_p,
                "old_base_score": base_score,
                "old_base_len_stop": base_len,
                "old_base_runaway_strict": base_runaway,
            }
        )
    print(f"[coord1800] loaded {len(items)} paired RULER-256k probe items for {checkpoint}", flush=True)
    return items


def _sample_mrcr_keys(per_window: int, seed: int) -> dict[str, list[tuple[str, str]]]:
    """Select exact same stratified (dataset, source_row) keys per window using post_lce baseline."""
    rng = random.Random(seed)
    selected: dict[str, list[tuple[str, str]]] = {}
    for win, rpath in BASELINE_MRCR_RECORDS["post_lce"].items():
        rec = read_record(rpath)
        reader = ReadView(rec.results_path)
        atts = terminal_attempts(
            reader,
            columns=("dataset", "source_row", "trial", "retry", "phase", "outcome", "stop_reason"),
        )
        len_keys = sorted(
            {(a["dataset"], a["source_row"]) for a in atts.values() if a["outcome"] in SCORED_OUTCOMES and a["stop_reason"] == "length"}
        )
        non_keys = sorted(
            {(a["dataset"], a["source_row"]) for a in atts.values() if a["outcome"] in SCORED_OUTCOMES and a["stop_reason"] != "length"}
        )
        n_len = min(len(len_keys), int(round(per_window * 0.75)))
        n_non = min(len(non_keys), per_window - n_len)
        if n_len + n_non < per_window:
            n_len = min(len(len_keys), per_window - n_non)
        picked = sorted(rng.sample(len_keys, n_len) + rng.sample(non_keys, n_non))
        selected[win] = picked
        print(f"[coord1800] sampled {win}: {len(picked)} items ({n_len} len_stop, {n_non} non_len)", flush=True)
    return selected


def _extract_nonce_and_expected(
    messages: list[dict[str, Any]], target: str, detail_obj: dict[str, Any] | None
) -> tuple[str, str]:
    nonce = ""
    expected = target or ""
    if isinstance(detail_obj, dict):
        inner = detail_obj.get("detail") if isinstance(detail_obj.get("detail"), dict) else detail_obj
        nonce = str(inner.get("nonce") or inner.get("random_string_to_prepend") or inner.get("prefix") or "")
        if not expected:
            expected = str(inner.get("expected") or inner.get("gold") or inner.get("answer") or "")
    if not nonce and messages:
        last_u = str(messages[-1].get("content") or "")
        m = PREPEND_RE.search(last_u)
        if m:
            nonce = m.group(1)
    if not nonce and expected:
        tok0 = expected.lstrip().split()[0] if expected.lstrip().split() else ""
        if len(tok0) >= 6:
            nonce = tok0
    return nonce, expected


def _load_mrcr_probe_items(checkpoint: str, sampled_keys: dict[str, list[tuple[str, str]]], tok: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for win, keys in sampled_keys.items():
        wanted = set(keys)
        rpath = BASELINE_MRCR_RECORDS[checkpoint][win]
        rec = read_record(rpath)
        reader = ReadView(rec.results_path)
        run_blob = reader.read_blob(RUN_OBJECT)
        run_obj = json.loads(run_blob) if run_blob else {}
        protocol = EvaluationProtocol.model_validate(upgraded_protocol(run_obj["datasets"][0]["protocol"]))
        sampling = getattr(protocol, "sampling", None)
        max_tok = int(getattr(sampling, "max_tokens", None) or 4096)
        temp = float(getattr(sampling, "temperature", 0.0) if getattr(sampling, "temperature", None) is not None else 0.0)
        top_p = float(getattr(sampling, "top_p", 1.0) if getattr(sampling, "top_p", None) is not None else 1.0)
        print(f"[coord1800] {checkpoint} {win} protocol sampling: max_tokens={max_tok} temp={temp} top_p={top_p}", flush=True)

        atts = terminal_attempts(
            reader,
            columns=(
                "dataset",
                "source_row",
                "task_id",
                "trial",
                "retry",
                "phase",
                "outcome",
                "stop_reason",
                "completion_tokens",
                "result_blob",
            ),
        )
        matched_atts: dict[tuple[str, str], dict[str, Any]] = {}
        for a in atts.values():
            if a["outcome"] not in SCORED_OUTCOMES:
                continue
            if (a["dataset"], a["source_row"]) in wanted:
                tkey = (f"{a['dataset']}/{a['trial']}/{a['retry']}", a["task_id"])
                matched_atts[tkey] = a

        sample_map: dict[tuple[str, str], dict[str, Any]] = {}
        for s in logical_samples(reader, columns=("trial_id", "doc_id", "metrics", "grading", "output", "target")):
            tkey = (s["trial_id"], s["doc_id"])
            if tkey in matched_atts:
                sample_map[tkey] = s

        blob_names = [a["result_blob"] for a in matched_atts.values() if a.get("result_blob")]
        blobs: dict[str, bytes] = {}
        for i in range(0, len(blob_names), 8):
            blobs.update(reader.read_blobs(blob_names[i : i + 8]))

        for tkey, a in sorted(matched_atts.items()):
            s = sample_map.get(tkey)
            if s is None:
                continue
            raw_obj = json.loads(blobs[a["result_blob"]]) if a.get("result_blob") in blobs else None
            if not isinstance(raw_obj, dict) or not raw_obj.get("conversations"):
                continue
            conv = raw_obj["conversations"][-1]
            msgs = list(conv.get("messages") or [])
            # Drop trailing assistant turn to reconstruct exact input prompt messages
            while msgs and msgs[-1].get("role") == "assistant":
                msgs.pop()
            if not msgs:
                continue
            # Clean message dicts to role/content only
            clean_msgs = [{"role": str(m["role"]), "content": str(m.get("content") or "")} for m in msgs]

            detail_raw = (s.get("grading") or {}).get("detail")
            detail_obj = json.loads(detail_raw) if isinstance(detail_raw, str) else detail_raw
            nonce, expected = _extract_nonce_and_expected(clean_msgs, str(s.get("target") or ""), detail_obj)

            base_resp = str(s.get("output") or "")
            base_ids = list(conv.get("response_token_ids") or [])
            if not base_ids and base_resp:
                base_ids = tok.encode(base_resp, add_special_tokens=False)
            base_det = run_all_detectors(base_ids, base_resp)
            base_115 = compute_115_cheap_signals(base_resp, len(base_ids))
            base_len = str(a.get("stop_reason") or "") == "length"
            base_runaway = bool(base_det["exact_198"]["hit"] and (base_len or base_115["cheap_strict_115"]))
            base_any_loop = bool(
                base_det["exact_198"]["hit"]
                or base_det["skyrl_suffix_4"]["hit"]
                or base_det["jais_4copy_char"]["hit"]
                or base_115["cheap_strict_115"]
            )
            obs = dict(s.get("metrics") or {})
            base_score = float(obs.get("accuracy", obs.get("mrcr_accuracy", (s.get("grading") or {}).get("score", 0.0))))

            items.append(
                {
                    "window": win,
                    "dataset": a["dataset"],
                    "source_row": a["source_row"],
                    "messages": clean_msgs,
                    "nonce": nonce,
                    "expected": expected,
                    "max_tokens": max_tok,
                    "temperature": temp,
                    "top_p": top_p,
                    "base_score": base_score,
                    "base_len_stop": base_len,
                    "base_completion_tokens": int(a.get("completion_tokens") or len(base_ids)),
                    "base_exact_198": bool(base_det["exact_198"]["hit"]),
                    "base_runaway_strict": base_runaway,
                    "base_any_loop": base_any_loop,
                    "base_fake_chat": bool(FAKE_CHAT_RE.search(base_resp)),
                }
            )
    print(f"[coord1800] loaded {len(items)} paired MRCR probe items for {checkpoint}", flush=True)
    return items


async def _chat_messages(
    http: aiohttp.ClientSession,
    base_url: str,
    model_name: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p if temperature > 0 else 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
    }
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
                msg = ch.get("message") or {}
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                content = msg.get("content") or ""
                full_text = (
                    f"<think>{reasoning}</think>\n\n{content}"
                    if (reasoning and content)
                    else (f"<think>{reasoning}" if reasoning else content)
                )
                usage = data.get("usage") or {}
                return {
                    "ok": True,
                    "content": content,
                    "full_text": full_text,
                    "finish_reason": str(ch.get("finish_reason") or "unknown"),
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "latency_sec": round(time.monotonic() - t0, 3),
                }
        except Exception as exc:
            if attempt == 3:
                return {"ok": False, "error": str(exc)[:300], "latency_sec": round(time.monotonic() - t0, 3)}
            await asyncio.sleep(3.0 * (attempt + 1))
    return {"ok": False, "error": "unreachable", "latency_sec": round(time.monotonic() - t0, 3)}


async def _run_probes(
    spec: ProbeSpec,
    base_url: str,
    served_model_name: str,
    mrcr_items: list[dict[str, Any]],
    ruler_items: list[dict[str, Any]],
    tok: Any,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(spec.concurrency)
    conn = aiohttp.TCPConnector(limit=spec.concurrency + 16)
    t_all = time.monotonic()

    mrcr_rows: list[dict[str, Any]] = []
    ruler_rows: list[dict[str, Any]] = []
    copy_rows: list[dict[str, Any]] = []

    async with aiohttp.ClientSession(connector=conn) as http:
        if mrcr_items:
            t0 = time.monotonic()
            done = 0

            async def _do_mrcr(it: dict[str, Any]) -> dict[str, Any]:
                nonlocal done
                async with sem:
                    res = await _chat_messages(
                        http,
                        base_url,
                        served_model_name,
                        it["messages"],
                        temperature=it["temperature"],
                        top_p=it["top_p"],
                        max_tokens=it["max_tokens"],
                        seed=spec.seed,
                    )
                done += 1
                if done == 1 or done % 16 == 0 or done == len(mrcr_items):
                    print(
                        f"[coord1800] MRCR {spec.run_name}: {done}/{len(mrcr_items)} ({time.monotonic()-t0:.1f}s) "
                        f"ok={res.get('ok')} fin={res.get('finish_reason')} tok={res.get('completion_tokens')}",
                        flush=True,
                    )
                ok = bool(res.get("ok"))
                text = res.get("content", "") if ok else ""
                full_t = res.get("full_text", "") if ok else ""
                resp_ids = tok.encode(full_t, add_special_tokens=False) if full_t else []
                det = run_all_detectors(resp_ids, full_t)
                sig115 = compute_115_cheap_signals(full_t, len(resp_ids))
                is_len = res.get("finish_reason") == "length"
                runaway = bool(det["exact_198"]["hit"] and (is_len or sig115["cheap_strict_115"]))
                any_loop = bool(
                    det["exact_198"]["hit"]
                    or det["skyrl_suffix_4"]["hit"]
                    or det["jais_4copy_char"]["hit"]
                    or sig115["cheap_strict_115"]
                )
                score = 0.0
                prefix_hit = False
                if ok and it["nonce"] and it["expected"]:
                    rew = grade_nonce_similarity(it["expected"], it["nonce"], text)
                    score = float(rew.metrics.get("accuracy", rew.score))
                    prefix_hit = bool(rew.metrics.get("prefix_hit_rate", 0.0) >= 0.5)
                return {
                    "window": it["window"],
                    "dataset": it["dataset"],
                    "source_row": it["source_row"],
                    "ok": ok,
                    "error": res.get("error"),
                    "base_score": it["base_score"],
                    "treat_score": round(score, 5),
                    "prefix_hit": prefix_hit,
                    "base_len_stop": it["base_len_stop"],
                    "treat_len_stop": is_len,
                    "base_runaway_strict": it["base_runaway_strict"],
                    "treat_runaway_strict": runaway,
                    "base_any_loop": it["base_any_loop"],
                    "treat_any_loop": any_loop,
                    "treat_exact_198": bool(det["exact_198"]["hit"]),
                    "treat_exact_198_period": det["exact_198"]["period"],
                    "treat_skyrl_4": bool(det["skyrl_suffix_4"]["hit"]),
                    "treat_jais": bool(det["jais_4copy_char"]["hit"]),
                    "treat_cheap_115": bool(sig115["cheap_strict_115"]),
                    "treat_eot_leak": "<|eot_id|>" in full_t,
                    "base_fake_chat": it["base_fake_chat"],
                    "treat_fake_chat": bool(FAKE_CHAT_RE.search(full_t)),
                    "base_completion_tokens": it["base_completion_tokens"],
                    "treat_completion_tokens": int(res.get("completion_tokens", 0)),
                    "prompt_tokens": int(res.get("prompt_tokens", 0)),
                    "preview": text[:240],
                }

            mrcr_rows = await asyncio.gather(*(_do_mrcr(it) for it in mrcr_items))

        if ruler_items:
            t0 = time.monotonic()
            done = 0

            async def _do_ruler(it: dict[str, Any]) -> dict[str, Any]:
                nonlocal done
                async with sem:
                    res = await _chat_messages(
                        http,
                        base_url,
                        served_model_name,
                        it["messages"],
                        temperature=it["temperature"],
                        top_p=it["top_p"],
                        max_tokens=it["max_tokens"],
                        seed=spec.seed,
                    )
                done += 1
                if done == 1 or done % 16 == 0 or done == len(ruler_items):
                    print(
                        f"[coord1800] RULER {spec.run_name}: {done}/{len(ruler_items)} ({time.monotonic()-t0:.1f}s) "
                        f"ok={res.get('ok')} fin={res.get('finish_reason')} tok={res.get('completion_tokens')}",
                        flush=True,
                    )
                ok = bool(res.get("ok"))
                text = res.get("content", "") if ok else ""
                full_t = res.get("full_text", "") if ok else ""
                resp_ids = tok.encode(full_t, add_special_tokens=False) if full_t else []
                det = run_all_detectors(resp_ids, full_t)
                sig115 = compute_115_cheap_signals(full_t, len(resp_ids))
                is_len = res.get("finish_reason") == "length"
                runaway = bool(det["exact_198"]["hit"] and (is_len or sig115["cheap_strict_115"]))
                any_loop = bool(
                    det["exact_198"]["hit"]
                    or det["skyrl_suffix_4"]["hit"]
                    or det["jais_4copy_char"]["hit"]
                    or sig115["cheap_strict_115"]
                )
                score = _grade_ruler_simple(it["expected"], it["metric"], text) if ok else 0.0
                return {
                    "dataset": it["dataset"],
                    "source_row": it["source_row"],
                    "ok": ok,
                    "error": res.get("error"),
                    "old_base_score": it["old_base_score"],
                    "score": round(score, 5),
                    "len_stop": is_len,
                    "runaway_strict": runaway,
                    "any_loop": any_loop,
                    "exact_198": bool(det["exact_198"]["hit"]),
                    "exact_198_period": det["exact_198"]["period"],
                    "skyrl_4": bool(det["skyrl_suffix_4"]["hit"]),
                    "jais": bool(det["jais_4copy_char"]["hit"]),
                    "cheap_115": bool(sig115["cheap_strict_115"]),
                    "eot_leak": "<|eot_id|>" in full_t,
                    "completion_tokens": int(res.get("completion_tokens", 0)),
                    "prompt_tokens": int(res.get("prompt_tokens", 0)),
                    "preview": text[:200],
                }

            ruler_rows = await asyncio.gather(*(_do_ruler(it) for it in ruler_items))

        if spec.copy_pairs_per_family > 0:
            t0 = time.monotonic()
            copy_items = build_suite(seed=spec.seed, pairs_per_family=spec.copy_pairs_per_family)
            done = 0

            async def _do_copy(it: dict[str, Any]) -> dict[str, Any]:
                nonlocal done
                async with sem:
                    res = await _chat_messages(
                        http,
                        base_url,
                        served_model_name,
                        [{"role": "user", "content": it["prompt"]}],
                        temperature=0.6,
                        top_p=0.95,
                        max_tokens=8192,
                        seed=spec.seed,
                    )
                done += 1
                if done == 1 or done % 40 == 0 or done == len(copy_items):
                    print(
                        f"[coord1800] COPY {spec.run_name}: {done}/{len(copy_items)} ({time.monotonic()-t0:.1f}s) "
                        f"ok={res.get('ok')} fin={res.get('finish_reason')}",
                        flush=True,
                    )
                ok = bool(res.get("ok"))
                full_t = res.get("full_text", "") if ok else ""
                sc = (
                    score_response(it, full_t)
                    if ok
                    else {"passed": False, "reason": f"api_err:{res.get('error','')[:80]}", "completeness": 0.0}
                )
                resp_ids = tok.encode(full_t, add_special_tokens=False) if full_t else []
                det = run_all_detectors(resp_ids, full_t)
                return {
                    "id": it["id"],
                    "family": it["family"],
                    "mode": it["mode"],
                    "dist_bucket": it["dist_bucket"],
                    "dist_group": DIST_GROUP_MAP.get(it["dist_bucket"], it["dist_bucket"]),
                    "ok": ok,
                    "passed": bool(sc["passed"]),
                    "reason": sc["reason"],
                    "completeness": float(sc["completeness"]),
                    "finish_reason": res.get("finish_reason", "error"),
                    "eot_leak": "<|eot_id|>" in full_t,
                    "completion_tokens": int(res.get("completion_tokens", 0)),
                    "exact_198_hit": bool(det["exact_198"]["hit"]),
                    "exact_198_period": det["exact_198"]["period"],
                    "any_loop_hit": bool(det["exact_198"]["hit"] or det["skyrl_suffix_4"]["hit"] or det["jais_4copy_char"]["hit"]),
                }

            copy_rows = await asyncio.gather(*(_do_copy(it) for it in copy_items))

    def _agg_mrcr(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "n_ok": sum(1 for r in sub if r["ok"]),
            "old_broken_score": round(float(np.mean([r["base_score"] for r in sub])), 4),
            "score": round(float(np.mean([r["treat_score"] for r in sub])), 4),
            "prefix_hit_rate": round(float(np.mean([r["prefix_hit"] for r in sub])), 4),
            "len_stop": round(float(np.mean([r["treat_len_stop"] for r in sub])), 4),
            "runaway_strict": round(float(np.mean([r["treat_runaway_strict"] for r in sub])), 4),
            "any_loop": round(float(np.mean([r["treat_any_loop"] for r in sub])), 4),
            "exact_198": round(float(np.mean([r["treat_exact_198"] for r in sub])), 4),
            "eot_leak": round(float(np.mean([r["treat_eot_leak"] for r in sub])), 4),
            "fake_chat": round(float(np.mean([r["treat_fake_chat"] for r in sub])), 4),
            "mean_tok": round(float(np.mean([r["treat_completion_tokens"] for r in sub])), 1),
        }

    def _agg_ruler(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "n_ok": sum(1 for r in sub if r["ok"]),
            "old_broken_score": round(float(np.mean([r["old_base_score"] for r in sub])), 4),
            "score": round(float(np.mean([r["score"] for r in sub])), 4),
            "len_stop": round(float(np.mean([r["len_stop"] for r in sub])), 4),
            "runaway_strict": round(float(np.mean([r["runaway_strict"] for r in sub])), 4),
            "any_loop": round(float(np.mean([r["any_loop"] for r in sub])), 4),
            "exact_198": round(float(np.mean([r["exact_198"] for r in sub])), 4),
            "eot_leak": round(float(np.mean([r["eot_leak"] for r in sub])), 4),
            "mean_tok": round(float(np.mean([r["completion_tokens"] for r in sub])), 1),
        }

    def _agg_copy(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        c_sub = [r for r in sub if r["mode"] == "copy_req"]
        p_sub = [r for r in sub if r["mode"] == "progress_req"]
        return {
            "n": len(sub),
            "n_ok": sum(1 for r in sub if r["ok"]),
            "overall_pass": round(float(np.mean([r["passed"] for r in sub])), 4),
            "copy_req_pass": round(float(np.mean([r["passed"] for r in c_sub])) if c_sub else 0.0, 4),
            "progress_req_pass": round(float(np.mean([r["passed"] for r in p_sub])) if p_sub else 0.0, 4),
            "mean_completeness": round(float(np.mean([r["completeness"] for r in sub])), 4),
            "length_stop_rate": round(float(np.mean([r["finish_reason"] == "length" for r in sub])), 4),
            "eot_leak_rate": round(float(np.mean([r["eot_leak"] for r in sub])), 4),
            "exact_198_rate": round(float(np.mean([r["exact_198_hit"] for r in sub])), 4),
            "any_loop_rate": round(float(np.mean([r["any_loop_hit"] for r in sub])), 4),
            "mean_completion_tokens": round(float(np.mean([r["completion_tokens"] for r in sub])), 1),
        }

    summary = {
        "run_name": spec.run_name,
        "checkpoint": spec.checkpoint,
        "hook_name": spec.hook_name or "unrepaired",
        "served_model_name": served_model_name,
        "wall_sec": round(time.monotonic() - t_all, 1),
        "mrcr": {
            "overall": _agg_mrcr(mrcr_rows),
            "by_window": {
                w: _agg_mrcr([r for r in mrcr_rows if r["window"] == w])
                for w in ("mrcr-32k", "mrcr-65k", "mrcr-128k", "mrcr-256k")
            },
        },
        "ruler_256k": _agg_ruler(ruler_rows),
        "copy_suite": {
            "overall": _agg_copy(copy_rows),
            "by_family": {f: _agg_copy([r for r in copy_rows if r["family"] == f]) for f in FAMILIES},
            "by_dist_group": {dg: _agg_copy([r for r in copy_rows if r["dist_group"] == dg]) for dg in ("lt_2048", "2048_4096", "gt_4096")},
        },
    }
    return {"summary": summary, "mrcr_rows": mrcr_rows, "ruler_rows": ruler_rows, "copy_rows": copy_rows}


def _remote_entry(spec: ProbeSpec) -> None:
    configure_coreweave_s3()
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/coord1800_tok"))

    mrcr_items: list[dict[str, Any]] = []
    if spec.mrcr_per_window > 0:
        sampled = _sample_mrcr_keys(spec.mrcr_per_window, spec.seed)
        mrcr_items = _load_mrcr_probe_items(spec.checkpoint, sampled, tok)

    ruler_items: list[dict[str, Any]] = []
    if spec.ruler_n > 0:
        r_sampled = _sample_ruler_keys(spec.ruler_n, spec.seed)
        ruler_items = _load_ruler_probe_items(spec.checkpoint, r_sampled, tok)

    meta = CHECKPOINTS[spec.checkpoint]
    base = load_model_config(MODEL_CATALOG_DIR / "open-athena/Mochi-SFT-step400407.yaml")
    vllm_extra_args = _strip_default_chat_template_kwargs(base.serve.vllm_extra_args)
    served_name = spec.hook_name if spec.hook_name else str(meta["name"])
    max_len = 262_144 if (spec.mrcr_per_window > 0 or spec.ruler_n > 0) else 65_536
    hf_overrides = meta["hf_overrides"] if max_len > 65_536 else None

    model = replace(
        base,
        name=served_name,
        location=str(meta["location"]),
        revision=None,
        tokenizer=marin_tokenizer,
        tokenizer_revision=TOKENIZER_REVISION,
        apply_chat_template=True,
        serve=replace(
            base.serve,
            tensor_parallel_size=1,
            data_parallel_size=16,
            max_model_len=max_len,
            hf_overrides=hf_overrides,
            chat_template=MARIN_CHAT_TEMPLATE,
            auto_overrides=False,
            vllm_extra_args=vllm_extra_args,
        ),
    )

    accelerator = _EVAL_HARDWARE.select(model, default_platform(model), None)
    runtime_env = dict(env_vars_from_keys(EVAL_RUNTIME_ENV_KEYS))
    if hf_overrides is not None:
        runtime_env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"

    cfg = inference_config_for_model(
        model,
        accelerator,
        env_vars=runtime_env,
        api_model=served_name,
        priority=job_pb2.PRIORITY_BAND_BATCH,
        instances=1,
        request_timeout_seconds=7200,
    )
    prepared = prepare_inference(cfg)
    with serve_inference(prepared) as session:
        addr = iris_ctx().client.resolve_endpoint(session.endpoint_name).rstrip("/")
        base_url = f"http://{addr}/v1" if not addr.startswith("http") else f"{addr}/v1"
        print(f"[coord1800] Serving {served_name} ({spec.checkpoint}, max_len={max_len}) at {base_url}", flush=True)
        result = asyncio.run(_run_probes(spec, base_url, served_name, mrcr_items, ruler_items, tok))

    ofs, op = fs_factory.url_to_fs(spec.out_s3)
    sum_bytes = json.dumps(result["summary"], indent=2).encode("utf-8")
    with ofs.open(op, "wb") as f:
        f.write(sum_bytes)
    with ofs.open(op.replace(".json", "_mrcr.jsonl.gz"), "wb") as f:
        f.write(gzip.compress("\n".join(json.dumps(r) for r in result["mrcr_rows"]).encode("utf-8")))
    with ofs.open(op.replace(".json", "_ruler.jsonl.gz"), "wb") as f:
        f.write(gzip.compress("\n".join(json.dumps(r) for r in result["ruler_rows"]).encode("utf-8")))
    with ofs.open(op.replace(".json", "_copy.jsonl.gz"), "wb") as f:
        f.write(gzip.compress("\n".join(json.dumps(r) for r in result["copy_rows"]).encode("utf-8")))

    print("COORD1800_PROBE_BEGIN", flush=True)
    print(sum_bytes.decode("utf-8"), flush=True)
    print("COORD1800_PROBE_END", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--checkpoint", choices=tuple(CHECKPOINTS), required=True)
    parser.add_argument("--hook-name", default="")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--out-s3", default=None)
    parser.add_argument("--mrcr-per-window", type=int, default=16)
    parser.add_argument("--ruler-n", type=int, default=64)
    parser.add_argument("--copy-pairs-per-family", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()

    out_s3 = args.out_s3 or f"{DEFAULT_OUT_PREFIX}/{args.run_name}.json"
    spec = ProbeSpec(
        checkpoint=args.checkpoint,
        hook_name=args.hook_name,
        run_name=args.run_name,
        out_s3=out_s3,
        mrcr_per_window=args.mrcr_per_window,
        ruler_n=args.ruler_n,
        copy_pairs_per_family=args.copy_pairs_per_family,
        concurrency=args.concurrency,
        seed=args.seed,
    )
    if args.worker:
        _remote_entry(spec)
        return 0

    launch_env = env_vars_from_keys(EVAL_ENV_KEYS)
    launch_env.pop("MARIN_PREFIX", None)
    if args.checkpoint == "pre_lce" and (args.mrcr_per_window > 0 or args.ruler_n > 0):
        launch_env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
    constraints = [Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value="cw-us-east-08a")]
    cmd = [
        "python",
        "logbooks/203-loop-sae/scripts/test_base_h3orth_transfer.py",
        "--worker",
        "--job-name",
        args.job_name,
        "--checkpoint",
        args.checkpoint,
        "--hook-name",
        args.hook_name,
        "--run-name",
        args.run_name,
        "--out-s3",
        out_s3,
        "--mrcr-per-window",
        str(args.mrcr_per_window),
        "--ruler-n",
        str(args.ruler_n),
        "--copy-pairs-per-family",
        str(args.copy_pairs_per_family),
        "--concurrency",
        str(args.concurrency),
        "--seed",
        str(args.seed),
    ]
    desc = f"COORD-1800 (#202) Item 2 FIXED-STOP transfer probe: {args.run_name} ({args.checkpoint}, hook={args.hook_name or 'none'})"
    with open_iris_client(cluster_name="marin", workspace=find_project_root()) as client:
        job = client.submit(
            entrypoint=Entrypoint.from_command(*cmd),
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
            tags=job_pb2.JobTags(category=JobCategory.EVALUATION, gh_issue=ISSUE_URL),
            description=desc,
        )
        print(f"Submitted Iris job: {job.job_id} -> {out_s3}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
