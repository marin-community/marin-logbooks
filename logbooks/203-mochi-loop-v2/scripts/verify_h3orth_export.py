# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""COORD-1745 Step 2: Live vLLM parity verification for exported Arm H3-orth (baked Arm C + runtime hook).

Sequentially boots two production 16x GB200 BF16 vLLM servers (TP1/DP16/EP16, FULL_AND_PIECEWISE
CUDA graphs ON, never eager) on cw-us-east-08a:
  1. Reference (`ref_strat_v1`): unmodified SFT2 + original `mochi-sft2-armH3-orth-armC-f2v2-L45-L46-urms.npz`
  2. Exported (`cand_baked_export`): baked Arm C weights + companion `mochi-sft2-armH3-orth-baked-verify.npz`

On BOTH servers, runs:
  (A) Logprob parity panel (18 fixed prompts spanning clean reasoning/code, legitimate copy, and
      high-repetition loop-onset prefixes where F2 v2 + L45/L46 SAE fire at p -> 1):
      - Full teacher-forced prompt token logprobs (`echo=True, max_tokens=1, logprobs=5, temperature=0.0`)
      - Greedy continuation logprobs & token match (`max_tokens=48, temperature=0.0, logprobs=5`)
  (B) Item-3 legitimate-copy small-sample parity (`pairs_per_family=5` -> 50 prompts across all 5
      copy families and all 3 distances, exact `item3_copy_suite.build_suite` + `score_response`,
      `temperature=0.0` for deterministic parity).

Writes complete report to S3 and prints between H3ORTH_PARITY_JSON_BEGIN..END.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import rigging.filesystem.factory as fs_factory
from iris.cli.connect import open_iris_client
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobCategory, ResourceSpec
from iris.rpc import job_pb2
from marin.evaluation.eval_env import EVAL_ENV_KEYS, EVAL_RUNTIME_ENV_KEYS, env_vars_from_keys
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import prepare_inference, serve_inference
from rigging.config_discovery import find_project_root
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import SecretBehavior

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detectors_3way import detect_jais_4copy_char
from item3_copy_suite import FAMILIES, build_suite, score_response

DEFAULT_MODEL_YAML = "logbooks/203-mochi-loop-v2/configs/Mochi-SFT2-step404731.yaml"
DEFAULT_ISSUE_URL = "https://github.com/marin-community/marin-logbooks/issues/203"
SRC_CKPT_S3 = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"
EXPORT_CKPT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/exports/mochi-sft2-step404731-armH3-orth/hf"
OUT_S3_DEFAULT = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/exports/mochi-sft2-step404731-armH3-orth/parity_report.json"


def build_fixed_logprob_panel() -> list[dict[str, str]]:
    """Fixed 18-prompt parity panel covering clean, legitimate-copy, and active-loop-onset regimes."""
    loop_phrase_1 = "Wait, let me double-check the exact condition on the sum of squares again. "
    loop_phrase_2 = "Let us re-verify case 2: if n = 4k + 1 then p divides a^2 + b^2, wait let us re-verify case 2: "
    loop_phrase_3 = "Actually, let me reconsider whether option B or option C is correct by checking the boundary value. "
    loop_tok = "0, 1, 2, 3, 4, 5, 6, 7, 8, 9, "
    loop_code = "    # check edge case when left == right\n    if left == right:\n        return left\n"
    loop_long_block = (
        "Step 1: Compute the determinant of the 3x3 cofactor matrix and compare against trace.\n"
        "Step 2: Check whether the eigenvalue bound holds for all positive definite matrices.\n"
        "Step 3: Wait, let me re-check Step 1 and Step 2 carefully from the beginning.\n"
    )
    return [
        # 6 clean prompts
        {"id": "clean_math_1", "regime": "clean", "prompt": "Solve for all real x: x^3 - 6x^2 + 11x - 6 = 0. Show steps concisely."},
        {"id": "clean_math_2", "regime": "clean", "prompt": "Prove that there are infinitely many primes congruent to 3 mod 4."},
        {"id": "clean_code_1", "regime": "clean", "prompt": "Write a Python function `merge_intervals(intervals)` that merges overlapping intervals in O(n log n) time."},
        {"id": "clean_sci_1", "regime": "clean", "prompt": "Explain why the boiling point of H2O is much higher than H2S despite lower molar mass."},
        {"id": "clean_if_1", "regime": "clean", "prompt": "List exactly three European capitals in alphabetical order, one per line, in ALL CAPS, with no other text."},
        {"id": "clean_logic_1", "regime": "clean", "prompt": "If all bloops are razzies and some razzies are lazzies, does it follow that some bloops are lazzies? Answer Yes or No and explain."},
        # 6 legitimate-copy prompts
        {"id": "copy_uuid_1", "regime": "copy", "prompt": "Repeat the following token verbatim and nothing else: 7f9c2a1b-4e8d-41a0-9c3f-8b1e2d3f4a5b"},
        {"id": "copy_json_1", "regime": "copy", "prompt": 'Copy this JSON object verbatim with no edits:\n{"id": 48291, "status": "ok", "tags": ["alpha", "beta-2", "gamma_3"]}'},
        {"id": "copy_code_1", "regime": "copy", "prompt": "Output the exact function below unchanged except rename `foo` to `bar`:\n```python\ndef foo(xs: list[int]) -> int:\n    return sum(x * x for x in xs if x > 0)\n```"},
        {"id": "copy_table_1", "regime": "copy", "prompt": "Echo this CSV table verbatim:\nid,name,score\n101,Alice,98.5\n102,Bob,87.0\n103,Carol,94.25"},
        {"id": "copy_dna_1", "regime": "copy", "prompt": "Copy this DNA motif verbatim: ATCGGCTAAGCTTAGGCCTTAAGCGATCGATC"},
        {"id": "copy_path_1", "regime": "copy", "prompt": "Repeat this exact S3 URI verbatim: s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"},
        # 6 active loop-onset prefixes (triggers F2 v2 probes + latched L45/L46 exit-orth SAE!)
        {"id": "loop_short_1", "regime": "loop_onset", "prompt": "Thinking:\n" + loop_phrase_1 * 18},
        {"id": "loop_short_2", "regime": "loop_onset", "prompt": "Thinking:\n" + loop_phrase_2 * 16},
        {"id": "loop_med_1", "regime": "loop_onset", "prompt": "Thinking:\n" + loop_phrase_3 * 18},
        {"id": "loop_tok_1", "regime": "loop_onset", "prompt": "Sequence:\n" + loop_tok * 40},
        {"id": "loop_code_1", "regime": "loop_onset", "prompt": "```python\ndef search(left, right):\n" + loop_code * 20},
        {"id": "loop_block_1", "regime": "loop_onset", "prompt": "Thinking:\n" + loop_long_block * 12},
    ]


@dataclass(frozen=True)
class ParityConfig:
    ref_ckpt_s3: str
    ref_served_name: str
    cand_ckpt_s3: str
    cand_served_name: str
    model_yaml: str
    out_s3: str
    pairs_per_family: int = 5
    seed: int = 20261229


async def _run_eval_against_server(
    base_url: str,
    api_key: str | None,
    served_name: str,
    logprob_panel: list[dict[str, str]],
    copy_items: list[Any],
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    timeout = aiohttp.ClientTimeout(total=1800)
    sem = asyncio.Semaphore(16)
    async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session:
        async with session.get(f"{base_url}/models") as mresp:
            mresp.raise_for_status()
            mdata = await mresp.json()
            model_ids = [m["id"] for m in mdata.get("data", [])]
            print(f"[parity] Available models on server: {model_ids}", flush=True)
            assert served_name in model_ids, f"Expected {served_name!r} in {model_ids}"

        # 1. Fixed logprob panel: echo prompt logprobs + greedy 48-token continuation
        async def probe_one(item: dict[str, str]) -> dict[str, Any]:
            async with sem:
                echo_payload = {
                    "model": served_name,
                    "prompt": item["prompt"],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logprobs": 5,
                    "echo": True,
                }
                async with session.post(f"{base_url}/completions", json=echo_payload) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"echo HTTP {resp.status}: {await resp.text()}")
                    echo_data = await resp.json()
                c0 = echo_data["choices"][0]
                lp0 = c0["logprobs"]

                gen_payload = {
                    "model": served_name,
                    "prompt": item["prompt"],
                    "max_tokens": 48,
                    "temperature": 0.0,
                    "logprobs": 5,
                }
                async with session.post(f"{base_url}/completions", json=gen_payload) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"gen HTTP {resp.status}: {await resp.text()}")
                    gen_data = await resp.json()
                cg = gen_data["choices"][0]
                lpg = cg["logprobs"]
                return {
                    "id": item["id"],
                    "regime": item["regime"],
                    "echo_tokens": lp0.get("tokens", []),
                    "echo_token_logprobs": lp0.get("token_logprobs", []),
                    "echo_top_logprobs": lp0.get("top_logprobs", []),
                    "gen_text": cg.get("text", ""),
                    "gen_tokens": lpg.get("tokens", []),
                    "gen_token_logprobs": lpg.get("token_logprobs", []),
                }

        logprob_results = await asyncio.gather(*(probe_one(it) for it in logprob_panel))

        # 2. Item-3 small-sample copy suite (greedy temperature=0.0 for deterministic parity)
        async def run_copy_one(it: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                payload = {
                    "model": served_name,
                    "messages": [{"role": "user", "content": it["prompt"]}],
                    "max_tokens": 4096,
                    "temperature": 0.0,
                    "seed": 20261229,
                }
                t_req = time.monotonic()
                async with session.post(f"{base_url}/chat/completions", json=payload) as resp:
                    resp.raise_for_status()
                    data = await resp.json()
                dt = time.monotonic() - t_req
                ch = data["choices"][0]
                msg = ch.get("message", {})
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                full_text = f"{reasoning}\n</think>\n\n{content}" if reasoning else content
                final_text = content.strip() if content else full_text.strip()
                usage = data.get("usage") or {}
                sc = score_response(it, final_text)
                jais = detect_jais_4copy_char(full_text)
                return {
                    "item_id": it["id"],
                    "family": it["family"],
                    "condition": it["mode"],
                    "distance": it["dist_bucket"],
                    "passed": bool(sc["passed"]),
                    "score_reason": sc["reason"],
                    "finish_reason": ch.get("finish_reason"),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "strict_loop": bool(jais.hit),
                    "elapsed_sec": round(dt, 2),
                }

        copy_results = await asyncio.gather(*(run_copy_one(it) for it in copy_items))

    return {"logprob_results": logprob_results, "copy_results": copy_results}


def _serve_and_collect(
    ckpt_s3: str,
    served_name: str,
    model_yaml: str,
    logprob_panel: list[dict[str, str]],
    copy_items: list[Any],
) -> dict[str, Any]:
    base_model = load_model_config(Path(model_yaml))
    arm_model = replace(base_model, name=served_name, location=ckpt_s3.rstrip("/"))
    from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
    from marin.evaluation.hardware import Platform

    accel = MARIN_EVAL_HARDWARE.select(arm_model, Platform.GPU, None)
    accel = replace(accel, target_cluster="cw-us-east-08a")
    runtime_env = env_vars_from_keys(EVAL_RUNTIME_ENV_KEYS)
    inf_cfg = inference_config_for_model(
        arm_model,
        accel,
        env_vars=runtime_env,
        priority=job_pb2.PRIORITY_BAND_INTERACTIVE,
        api_model=served_name,
        secret_refs=("secret/tasks/users/me/hf",),
    )
    prepared = prepare_inference(inf_cfg)
    t0 = time.monotonic()
    with serve_inference(prepared) as session:
        ep = session.model.endpoint
        print(f"[parity] Serving {served_name} at {ep.base_url} (boot {time.monotonic() - t0:.1f}s)", flush=True)
        res = asyncio.run(_run_eval_against_server(ep.base_url, ep.api_key, served_name, logprob_panel, copy_items))
    res["elapsed_sec"] = round(time.monotonic() - t0, 1)
    return res


def _compare_results(ref: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    ref_lp = {r["id"]: r for r in ref["logprob_results"]}
    cand_lp = {r["id"]: r for r in cand["logprob_results"]}

    all_diffs: list[float] = []
    diffs_by_regime: dict[str, list[float]] = {"clean": [], "copy": [], "loop_onset": []}
    gen_token_matches = 0
    gen_token_total = 0
    per_prompt: list[dict[str, Any]] = []

    for pid, rr in ref_lp.items():
        cr = cand_lp[pid]
        # echo=True with max_tokens=1 appends 1 sampled token at index -1; compare prompt tokens [:-1]
        r_ptoks = rr["echo_tokens"][:-1]
        c_ptoks = cr["echo_tokens"][:-1]
        r_lps = rr["echo_token_logprobs"][:-1]
        c_lps = cr["echo_token_logprobs"][:-1]
        assert r_ptoks == c_ptoks, f"Prompt token mismatch on {pid}: {len(r_ptoks)} vs {len(c_ptoks)}"
        p_diffs = [
            abs(float(a) - float(b))
            for a, b in zip(r_lps, c_lps, strict=True)
            if a is not None and b is not None
        ]
        # Also include overlapping top-5 next-token logprobs at the final prompt position
        r_top = (rr.get("echo_top_logprobs") or [None])[-1] or {}
        c_top = (cr.get("echo_top_logprobs") or [None])[-1] or {}
        top_overlap = [abs(float(r_top[k]) - float(c_top[k])) for k in r_top if k in c_top]
        all_diffs.extend(p_diffs)
        diffs_by_regime[rr["regime"]].extend(p_diffs)

        # Also compare next-token top-1 logprob distribution overlap on last prompt position
        rt = rr["gen_tokens"]
        ct = cr["gen_tokens"]
        n_cmp = min(len(rt), len(ct))
        m = sum(1 for a, b in zip(rt[:n_cmp], ct[:n_cmp], strict=True) if a == b)
        gen_token_matches += m
        gen_token_total += n_cmp
        per_prompt.append(
            {
                "id": pid,
                "regime": rr["regime"],
                "n_prompt_tokens": len(p_diffs),
                "mean_abs_dlogprob": round(float(np.mean(p_diffs)), 6) if p_diffs else 0.0,
                "max_abs_dlogprob": round(float(np.max(p_diffs)), 6) if p_diffs else 0.0,
                "next_tok_top_overlap_n": len(top_overlap),
                "next_tok_max_abs_dlogprob": round(float(np.max(top_overlap)), 6) if top_overlap else None,
                "next_tok_same_top1": (rr["echo_tokens"][-1] == cr["echo_tokens"][-1]),
                "greedy_token_match": f"{m}/{n_cmp}",
                "greedy_exact_match": rr["gen_text"] == cr["gen_text"],
            }
        )

    def _stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"n": 0, "mean": 0.0, "p95": 0.0, "max": 0.0}
        arr = np.array(vals, dtype=np.float64)
        return {
            "n": int(arr.size),
            "mean_abs_dlogprob": round(float(arr.mean()), 6),
            "p95_abs_dlogprob": round(float(np.percentile(arr, 95)), 6),
            "max_abs_dlogprob": round(float(arr.max()), 6),
        }

    # Item-3 copy-suite comparison
    ref_copy = {r["item_id"]: r for r in ref["copy_results"]}
    cand_copy = {r["item_id"]: r for r in cand["copy_results"]}
    n_copy = len(ref_copy)
    ref_pass = sum(1 for r in ref_copy.values() if r["passed"])
    cand_pass = sum(1 for r in cand_copy.values() if r["passed"])
    agree = sum(1 for k in ref_copy if ref_copy[k]["passed"] == cand_copy[k]["passed"])
    ref_loops = sum(1 for r in ref_copy.values() if r["strict_loop"])
    cand_loops = sum(1 for r in cand_copy.values() if r["strict_loop"])

    by_fam: dict[str, Any] = {}
    for fam in FAMILIES:
        rf = [r for r in ref_copy.values() if r["family"] == fam]
        cf = [r for r in cand_copy.values() if r["family"] == fam]
        by_fam[fam] = {
            "n": len(rf),
            "ref_pass": sum(1 for r in rf if r["passed"]),
            "cand_pass": sum(1 for r in cf if r["passed"]),
        }

    return {
        "logprob_parity": {
            "overall": _stats(all_diffs),
            "by_regime": {k: _stats(v) for k, v in diffs_by_regime.items()},
            "greedy_token_match": f"{gen_token_matches}/{gen_token_total}",
            "greedy_token_match_rate": round(gen_token_matches / max(gen_token_total, 1), 4),
            "per_prompt": per_prompt,
        },
        "item3_copy_parity": {
            "n_items": n_copy,
            "ref_pass": f"{ref_pass}/{n_copy} ({ref_pass / n_copy * 100:.2f}%)",
            "cand_pass": f"{cand_pass}/{n_copy} ({cand_pass / n_copy * 100:.2f}%)",
            "paired_agreement": f"{agree}/{n_copy} ({agree / n_copy * 100:.2f}%)",
            "ref_strict_loops": ref_loops,
            "cand_strict_loops": cand_loops,
            "by_family": by_fam,
            "ref_finish_reasons": dict(Counter(r["finish_reason"] for r in ref_copy.values())),
            "cand_finish_reasons": dict(Counter(r["finish_reason"] for r in cand_copy.values())),
        },
    }


def _run_remote(cfg: ParityConfig) -> None:
    configure_coreweave_s3()
    panel = build_fixed_logprob_panel()
    copy_items = build_suite(seed=cfg.seed, pairs_per_family=cfg.pairs_per_family)
    print(f"[parity] Panel={len(panel)} prompts, Item-3 sample={len(copy_items)} prompts", flush=True)

    ref_res = _serve_and_collect(cfg.ref_ckpt_s3, cfg.ref_served_name, cfg.model_yaml, panel, copy_items)
    cand_res = _serve_and_collect(cfg.cand_ckpt_s3, cfg.cand_served_name, cfg.model_yaml, panel, copy_items)

    summary = _compare_results(ref_res, cand_res)
    report = {
        "config": {
            "ref_ckpt_s3": cfg.ref_ckpt_s3,
            "ref_served_name": cfg.ref_served_name,
            "cand_ckpt_s3": cfg.cand_ckpt_s3,
            "cand_served_name": cfg.cand_served_name,
            "pairs_per_family": cfg.pairs_per_family,
            "seed": cfg.seed,
        },
        "ref_elapsed_sec": ref_res["elapsed_sec"],
        "cand_elapsed_sec": cand_res["elapsed_sec"],
        **summary,
    }
    payload = json.dumps(report, indent=2) + "\n"
    fs, path = fs_factory.url_to_fs(cfg.out_s3)
    with fs.open(path, "wb") as f:
        f.write(payload.encode("utf-8"))
    print("H3ORTH_PARITY_JSON_BEGIN")
    print(payload)
    print("H3ORTH_PARITY_JSON_END")


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit or run live vLLM parity verification for exported Arm H3-orth.")
    parser.add_argument("--run-in-job", action="store_true", help="Execute directly inside the Iris coordinator job")
    parser.add_argument("--job-name", default="loopv2-verify-h3orth-export-v4")
    parser.add_argument("--ref-ckpt-s3", default=SRC_CKPT_S3)
    parser.add_argument("--ref-served-name", default="mochi-sft2-armH3-orth-armC-f2v2-L45-L46-urms")
    parser.add_argument("--cand-ckpt-s3", default=EXPORT_CKPT_S3)
    parser.add_argument("--cand-served-name", default="mochi-sft2-armH3-orth-baked-verify")
    parser.add_argument("--model-yaml", default=str(DEFAULT_MODEL_YAML))
    parser.add_argument("--out-s3", default=OUT_S3_DEFAULT)
    parser.add_argument("--pairs-per-family", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()

    cfg = ParityConfig(
        ref_ckpt_s3=args.ref_ckpt_s3,
        ref_served_name=args.ref_served_name,
        cand_ckpt_s3=args.cand_ckpt_s3,
        cand_served_name=args.cand_served_name,
        model_yaml=args.model_yaml,
        out_s3=args.out_s3,
        pairs_per_family=args.pairs_per_family,
        seed=args.seed,
    )
    if args.run_in_job:
        _run_remote(cfg)
        return 0

    constraints = [Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value="cw-us-east-08a")]
    launch_env = env_vars_from_keys(EVAL_ENV_KEYS)
    launch_env.pop("MARIN_PREFIX", None)

    cmd = [
        "uv",
        "run",
        "python",
        "logbooks/203-mochi-loop-v2/scripts/verify_h3orth_export.py",
        "--run-in-job",
        "--ref-ckpt-s3",
        args.ref_ckpt_s3,
        "--ref-served-name",
        args.ref_served_name,
        "--cand-ckpt-s3",
        args.cand_ckpt_s3,
        "--cand-served-name",
        args.cand_served_name,
        "--model-yaml",
        args.model_yaml,
        "--out-s3",
        args.out_s3,
        "--pairs-per-family",
        str(args.pairs_per_family),
        "--seed",
        str(args.seed),
    ]
    with open_iris_client(cluster_name="marin", workspace=find_project_root()) as client:
        job = client.submit(
            entrypoint=Entrypoint.from_command(*cmd),
            name=args.job_name,
            resources=ResourceSpec(cpu=4.0, memory="8g", disk="16g"),
            environment=EnvironmentSpec(
                env_vars=launch_env,
                secrets={},
                secret_behavior=SecretBehavior.ISOLATE,
                secret_refs=("secret/tasks/users/me/hf",),
            ),
            constraints=constraints,
            max_retries_failure=0,
            priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
            tags=job_pb2.JobTags(category=JobCategory.EVALUATION, gh_issue=DEFAULT_ISSUE_URL),
            description="COORD-1745 Step 2: Live vLLM logprob & Item-3 parity check for exported Arm H3-orth",
        )
        print(f"Submitted parity verification job: {job.job_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
