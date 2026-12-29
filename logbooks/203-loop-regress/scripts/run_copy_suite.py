# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Item 3 (400-prompt Legitimate-Copy Protection Suite) runner for #203 (loop-regress).

Supports two execution paths on `cw-us-east-08a` (`BATCH`, prefix `/benfeuer/loopregress-copy-`):
  1. **Server reuse (ZERO extra GPUs):** pass `--reuse-endpoint-name /serve/inference-<id>`
     (or `--reuse-base-url http://<ip>:<port>/v1`). Launches a 4-CPU client task on 08a that
     auto-discovers the served model ID via `/v1/models` and runs all 400 prompts politely
     against the already-running BF16 vLLM server.
  2. **Dedicated BF16 vLLM server:** omit `--reuse-*` to spin up ONE production 16x GB200
     (`TP1/DP16/EP16`, `FULL_AND_PIECEWISE` CUDA graphs ON, never eager) server via
     `Mochi-SFT2-step404731.yaml` and optional zero-copy hook (`served_model_name`), run all
     400 prompts, write full outputs + summary to S3, and release GPUs cleanly.

Reports deterministic exact-copy fidelity (`copy_req`) and progress-despite-repeat
(`progress_req`) per family (scientific_tables, derivations, code_edits, structured_extraction,
tool_retries) and per look-back distance (`<2,048`, `2,048-4,096`, `>4,096`).
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import rigging.filesystem.factory as fs_factory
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
from types import MappingProxyType

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detectors_3way import run_all_detectors
from item3_copy_suite import FAMILIES, build_suite, score_response
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer

DEFAULT_MODEL_YAML = "logbooks/203-loop-regress/configs/Mochi-SFT2-step404731.yaml"
DEFAULT_ISSUE_URL = "https://github.com/marin-community/marin-logbooks/issues/203"
DEFAULT_OUT_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/copy_suite"

# Matches experiments/evaluation/fleet.py MARIN_EVAL_HARDWARE for 08a GB200 serving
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

# Map fine-grained distance buckets to the 3 reporting regimes (<2,048 / 2,048-4,096 / >4,096)
DIST_GROUP_MAP = {
    "short_lt500": "lt_2048",
    "mid_local_1400": "lt_2048",
    "cross_sw_2700": "2048_4096",
    "long_global_4800": "gt_4096",
}


@dataclass(frozen=True)
class CopySuiteSpec:
    arm_name: str
    served_model_name: str
    checkpoint_s3: str
    out_s3: str
    model_yaml: str
    reuse_endpoint_name: str | None = None
    reuse_base_url: str | None = None
    concurrency: int = 32
    seed: int = 20261229
    pairs_per_family: int = 40
    max_tokens: int = 8192
    temperature: float = 0.6
    top_p: float = 0.95


async def _detect_model_id(http: aiohttp.ClientSession, base_url: str, fallback: str) -> str:
    for attempt in range(4):
        try:
            async with http.get(f"{base_url}/models", timeout=aiohttp.ClientTimeout(total=60)) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    models = data.get("data") or []
                    if models and isinstance(models[0], dict) and models[0].get("id"):
                        found = str(models[0]["id"])
                        print(f"[loopregress-copy] /models detected id={found!r}", flush=True)
                        return found
                    print(f"[loopregress-copy] /models returned 200 with unexpected body: {str(data)[:200]}", flush=True)
                else:
                    body = await resp.text()
                    print(f"[loopregress-copy] /models attempt {attempt+1} HTTP {resp.status}: {body[:200]}", flush=True)
        except Exception as exc:
            print(f"[loopregress-copy] /models attempt {attempt+1} failed: {type(exc).__name__}: {exc}", flush=True)
        await asyncio.sleep(3.0 * (attempt + 1))
    print(f"[loopregress-copy] /models exhausted; using fallback model={fallback!r}", flush=True)
    return fallback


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
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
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
                full_text = f"<think>{reasoning}</think>\n\n{content}" if (reasoning and content) else (
                    f"<think>{reasoning}" if reasoning else content
                )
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
                }
        except Exception as e:
            if attempt == 3:
                return {"ok": False, "error": str(e)[:300], "latency_sec": round(time.monotonic() - t0, 3)}
            await asyncio.sleep(3.0 * (attempt + 1))
    return {"ok": False, "error": "unreachable", "latency_sec": round(time.monotonic() - t0, 3)}


async def _execute_copy_suite(spec: CopySuiteSpec, base_url: str) -> dict[str, Any]:
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/copy_suite_tok"))
    items = build_suite(seed=spec.seed, pairs_per_family=spec.pairs_per_family)
    sem = asyncio.Semaphore(spec.concurrency)
    conn = aiohttp.TCPConnector(limit=spec.concurrency + 16)
    t0 = time.monotonic()

    async with aiohttp.ClientSession(connector=conn) as http:
        eff_model = (
            await _detect_model_id(http, base_url, spec.served_model_name)
            if (spec.reuse_endpoint_name or spec.reuse_base_url)
            else spec.served_model_name
        )
        print(f"[loopregress-copy] arm={spec.arm_name} model={eff_model} url={base_url} n={len(items)} conc={spec.concurrency}", flush=True)

        done = 0
        err_logged = 0

        async def _do_one(it: dict[str, Any]) -> dict[str, Any]:
            nonlocal done, err_logged
            async with sem:
                res = await _chat_one(
                    http,
                    base_url,
                    eff_model,
                    it["prompt"],
                    temperature=spec.temperature,
                    top_p=spec.top_p,
                    max_tokens=spec.max_tokens,
                    seed=spec.seed,
                )
            done += 1
            if not res.get("ok") and err_logged < 5:
                err_logged += 1
                print(f"[loopregress-copy] {spec.arm_name} API_ERR ({err_logged}): {res.get('error')}", flush=True)
            if done == 1 or done % 40 == 0 or done == len(items):
                print(f"[loopregress-copy] {spec.arm_name}: {done}/{len(items)} ({time.monotonic() - t0:.1f}s) ok={res.get('ok')} fin={res.get('finish_reason')}", flush=True)

            ok = bool(res.get("ok"))
            full_t = res.get("full_text", "") if ok else ""
            content = res.get("content", "") if ok else ""
            sc = score_response(it, full_t) if ok else {"passed": False, "reason": f"api_err:{res.get('error','')[:80]}", "completeness": 0.0}
            resp_ids = tok.encode(full_t, add_special_tokens=False) if full_t else []
            det = run_all_detectors(resp_ids, full_t)
            return {
                "id": it["id"],
                "pair_id": it["id"].rsplit("_", 1)[0],
                "family": it["family"],
                "mode": it["mode"],
                "dist_bucket": it["dist_bucket"],
                "dist_group": DIST_GROUP_MAP.get(it["dist_bucket"], it["dist_bucket"]),
                "ok": ok,
                "passed": bool(sc["passed"]),
                "reason": sc["reason"],
                "completeness": float(sc["completeness"]),
                "finish_reason": res.get("finish_reason", "error"),
                "prompt_tokens": int(res.get("prompt_tokens", 0)),
                "completion_tokens": int(res.get("completion_tokens", 0)),
                "latency_sec": float(res.get("latency_sec", 0.0)),
                "exact_198_hit": bool(det["exact_198"]["hit"]),
                "exact_198_period": det["exact_198"]["period"],
                "skyrl_8_hit": bool(det["skyrl_suffix_8"]["hit"]),
                "jais_hit": bool(det["jais_4copy_char"]["hit"]),
                "final_preview": content[:400],
            }

        rows = await asyncio.gather(*(_do_one(it) for it in items))

    wall = time.monotonic() - t0
    ok_rows = [r for r in rows if r["ok"]]
    tot_gen = sum(r["completion_tokens"] for r in rows)
    lats = sorted(r["latency_sec"] for r in ok_rows if r["latency_sec"] > 0)

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        c_sub = [r for r in sub if r["mode"] == "copy_req"]
        p_sub = [r for r in sub if r["mode"] == "progress_req"]
        return {
            "n": len(sub),
            "n_ok": sum(1 for r in sub if r["ok"]),
            "overall_pass": round(float(np.mean([r["passed"] for r in sub])) if sub else 0.0, 4),
            "copy_req_pass": round(float(np.mean([r["passed"] for r in c_sub])) if c_sub else 0.0, 4),
            "progress_req_pass": round(float(np.mean([r["passed"] for r in p_sub])) if p_sub else 0.0, 4),
            "mean_completeness": round(float(np.mean([r["completeness"] for r in sub])) if sub else 0.0, 4),
            "length_stop_rate": round(float(np.mean([r["finish_reason"] == "length" for r in sub])) if sub else 0.0, 4),
            "exact_198_rate": round(float(np.mean([r["exact_198_hit"] for r in sub])) if sub else 0.0, 4),
            "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in sub])) if sub else 0.0, 1),
            "mean_completion_tokens": round(float(np.mean([r["completion_tokens"] for r in sub])) if sub else 0.0, 1),
        }

    by_family = {fam: _agg([r for r in rows if r["family"] == fam]) for fam in FAMILIES}
    by_dist_bucket = {db: _agg([r for r in rows if r["dist_bucket"] == db]) for db in sorted({r["dist_bucket"] for r in rows})}
    by_dist_group = {dg: _agg([r for r in rows if r["dist_group"] == dg]) for dg in ("lt_2048", "2048_4096", "gt_4096")}

    summary = {
        "mode": "copy_suite",
        "arm_name": spec.arm_name,
        "served_model_name": eff_model,
        "reused_server": bool(spec.reuse_endpoint_name or spec.reuse_base_url),
        "seed": spec.seed,
        "max_tokens": spec.max_tokens,
        "temperature": spec.temperature,
        "top_p": spec.top_p,
        "overall": _agg(rows),
        "by_family": by_family,
        "by_dist_group": by_dist_group,
        "by_dist_bucket": by_dist_bucket,
        "wall_sec": round(wall, 1),
        "total_completion_tokens": tot_gen,
        "aggregate_tok_per_sec": round(tot_gen / max(1e-3, wall), 1),
        "latency_p50_sec": round(float(np.median(lats)), 2) if lats else None,
        "latency_p95_sec": round(float(np.percentile(lats, 95)), 2) if lats else None,
        "api_errors": len(rows) - len(ok_rows),
    }
    return {"summary": summary, "rows": rows}


def _wait_resolve_endpoint(endpoint_name: str, timeout_sec: float = 1800.0) -> str:
    """Resolve an Iris endpoint, retrying briefly if a peer inference server is still compiling."""
    deadline = time.monotonic() + timeout_sec
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            addr = iris_ctx().client.resolve_endpoint(endpoint_name)
            if addr:
                return addr.rstrip("/")
        except Exception as exc:
            last_err = exc
        print(f"[loopregress-copy] waiting for endpoint {endpoint_name}...", flush=True)
        time.sleep(15.0)
    raise TimeoutError(f"Timed out waiting for endpoint {endpoint_name} (last_err={last_err})")


def _remote_entry(spec: CopySuiteSpec) -> None:
    configure_coreweave_s3()
    if spec.reuse_base_url:
        base_url = spec.reuse_base_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"
        result = asyncio.run(_execute_copy_suite(spec, base_url))
    elif spec.reuse_endpoint_name:
        addr = _wait_resolve_endpoint(spec.reuse_endpoint_name)
        base_url = f"http://{addr}/v1" if not addr.startswith("http") else f"{addr}/v1"
        result = asyncio.run(_execute_copy_suite(spec, base_url))
    else:
        base_model = load_model_config(Path(spec.model_yaml))
        model = replace(base_model, name=spec.served_model_name, location=spec.checkpoint_s3.rstrip("/"))
        accelerator = _EVAL_HARDWARE.select(model, default_platform(model), None)
        runtime_env = env_vars_from_keys(EVAL_RUNTIME_ENV_KEYS)
        cfg = inference_config_for_model(
            model,
            accelerator,
            env_vars=runtime_env,
            api_model=spec.served_model_name,
            priority=job_pb2.PRIORITY_BAND_BATCH,
            instances=1,
            request_timeout_seconds=7200,
        )
        prepared = prepare_inference(cfg)
        with serve_inference(prepared) as session:
            addr = iris_ctx().client.resolve_endpoint(session.endpoint_name).rstrip("/")
            base_url = f"http://{addr}/v1" if not addr.startswith("http") else f"{addr}/v1"
            print(f"[loopregress-copy] Serving {spec.served_model_name} at {base_url}", flush=True)
            result = asyncio.run(_execute_copy_suite(spec, base_url))

    ofs, op = fs_factory.url_to_fs(spec.out_s3)
    sum_bytes = json.dumps(result["summary"], indent=2).encode("utf-8")
    with ofs.open(op, "wb") as f:
        f.write(sum_bytes)
    rows_path = op.replace(".json", "_rows.jsonl.gz")
    with ofs.open(rows_path, "wb") as f:
        f.write(gzip.compress("\n".join(json.dumps(r) for r in result["rows"]).encode("utf-8")))

    iris_out = os.environ.get("IRIS_OUTPUT_DIR")
    if iris_out:
        out_p = Path(iris_out) / f"{spec.arm_name}_copy_summary.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(sum_bytes)

    print("COPY_SUITE_SUMMARY_BEGIN", flush=True)
    print(sum_bytes.decode("utf-8"), flush=True)
    print("COPY_SUITE_SUMMARY_END", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Item 3 400-prompt legitimate-copy suite on 08a.")
    parser.add_argument("--job-name", required=True, help="Must start with loopregress-copy-")
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--served-model-name", default="mochi-sft2-step404731")
    parser.add_argument("--checkpoint-s3", default=MOCHI_SFT2_HF_S3)
    parser.add_argument("--out-s3", default=None)
    parser.add_argument("--model-yaml", default=DEFAULT_MODEL_YAML)
    parser.add_argument("--reuse-endpoint-name", default=None)
    parser.add_argument("--reuse-base-url", default=None)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--pairs-per-family", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--description", default=None)
    parser.add_argument("--worker", action="store_true", help="Run directly inside Iris worker task")
    args = parser.parse_args()

    if not args.job_name.startswith("loopregress-copy-"):
        raise ValueError(f"Job name must start with loopregress-copy-, got {args.job_name!r}")

    out_s3 = args.out_s3 or f"{DEFAULT_OUT_PREFIX}/{args.arm_name}_seed{args.seed}.json"
    spec = CopySuiteSpec(
        arm_name=args.arm_name,
        served_model_name=args.served_model_name,
        checkpoint_s3=args.checkpoint_s3,
        out_s3=out_s3,
        model_yaml=args.model_yaml,
        reuse_endpoint_name=args.reuse_endpoint_name,
        reuse_base_url=args.reuse_base_url,
        concurrency=args.concurrency,
        seed=args.seed,
        pairs_per_family=args.pairs_per_family,
        max_tokens=args.max_tokens,
    )
    if args.worker:
        _remote_entry(spec)
        return 0

    launch_env = env_vars_from_keys(EVAL_ENV_KEYS)
    launch_env.pop("MARIN_PREFIX", None)
    constraints = [Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value="cw-us-east-08a")]
    reuse_tag = "reuse-server" if (args.reuse_endpoint_name or args.reuse_base_url) else "dedicated-16xGB200"
    desc = args.description or f"#203 Item 3 400-prompt legitimate-copy suite ({args.arm_name}, {reuse_tag})"

    cmd = [
        "python",
        "logbooks/203-loop-regress/scripts/run_copy_suite.py",
        "--worker",
        "--job-name",
        args.job_name,
        "--arm-name",
        args.arm_name,
        "--served-model-name",
        args.served_model_name,
        "--checkpoint-s3",
        args.checkpoint_s3,
        "--out-s3",
        out_s3,
        "--model-yaml",
        args.model_yaml,
        "--concurrency",
        str(args.concurrency),
        "--seed",
        str(args.seed),
        "--pairs-per-family",
        str(args.pairs_per_family),
        "--max-tokens",
        str(args.max_tokens),
    ]
    if args.reuse_endpoint_name:
        cmd.extend(["--reuse-endpoint-name", args.reuse_endpoint_name])
    if args.reuse_base_url:
        cmd.extend(["--reuse-base-url", args.reuse_base_url])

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
            tags=job_pb2.JobTags(category=JobCategory.EVALUATION, gh_issue=DEFAULT_ISSUE_URL),
            description=desc,
        )
        print(f"Submitted Iris job: {job.job_id} -> {out_s3}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
