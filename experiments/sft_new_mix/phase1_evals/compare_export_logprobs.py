# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Compare vLLM prompt logprobs between v9 schema-v1 F32 and v9 schema-v2 BF16 exports."""

import argparse
import json
import logging
import math

import numpy as np
import requests
from marin.inference.backend import ModelSpec
from marin.inference.config import ServingGeometry, VllmEngineConfig, VllmLauncherType, VllmSource
from marin.inference.iris_vllm import iris_vllm_launch
from marin.inference.vllm_backend import VllmBackend
from rigging.filesystem.s3_compat import configure_coreweave_s3

logger = logging.getLogger(__name__)

V9_SCHEMA1_URI = "s3://marin-rno2a/marin/checkpoints/snowball/phase1-n10000-repro/2026.12.16.5/hf/step-49"
V9_SCHEMA2_URI = "s3://marin-rno2a/marin/checkpoints/snowball/phase1-n10000-repro/2026.12.16.5/hf-v2-bf16/step-49"
GPU_COUNT = 8

FIXED_PROMPTS = (
    (
        "math_aime",
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n"
        "Find the number of ordered pairs of positive integers (a, b) such that a + b = 100 and gcd(a, b) = 5."
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n",
    ),
    (
        "tool_bfcl",
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        "You may call functions within <tool_call></tool_call> tags.\n"
        '<tools>\n{"name": "get_weather", "parameters": {"city": "string"}}\n</tools>'
        "<|eot_id|><|start_header_id|>user<|end_header_id|>\n"
        "What is the weather in Boston right now?"
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n",
    ),
    (
        "code_swe",
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n"
        "Fix the off-by-one bug in binary search:\n"
        "def bsearch(arr, x):\n"
        "    lo, hi = 0, len(arr)\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == x: return mid\n"
        "        elif arr[mid] < x: lo = mid + 1\n"
        "        else: hi = mid - 1\n"
        "    return -1\n"
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n",
    ),
    (
        "reasoning_prefix",
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n"
        "Explain why the sum of the first n odd positive integers equals n^2."
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
        "<|start_think|>Let's check for small n: n=1 gives 1, n=2 gives 1+3=4, n=3 gives 1+3+5=9.",
    ),
)


def _query_prompt_logprobs(weights_uri: str, model_name: str) -> dict[str, dict]:
    spec = ModelSpec(
        weights=weights_uri,
        api_model=model_name,
        num_chips=GPU_COUNT,
        tensor_parallel_size=None,
        dtype="bfloat16",
        max_model_len=32768,
        chat_template_content=None,
    )
    backend = VllmBackend(
        VllmEngineConfig(
            launcher=VllmLauncherType.CUDA,
            source=VllmSource.MARIN_FORK,
            max_num_batched_tokens=7168,
            max_num_seqs=8,
            extra_args=(
                "--enable-expert-parallel",
                "--model-loader-extra-config",
                '{"distributed":true}',
                "--no-enable-prefix-caching",
            ),
        ),
    )
    results: dict[str, dict] = {}
    with iris_vllm_launch(
        ServingGeometry(
            tensor_parallel_size=1, data_parallel_size=GPU_COUNT, pipeline_parallel_size=1, gpus_per_task=GPU_COUNT
        )
    ) as launch:
        with backend.start(spec, extra_args=launch.extra_cli_args, subprocess_env=launch.subprocess_env) as env:
            env.wait_until_ready()
            url = f"{env.server_url}/completions"
            for name, prompt in FIXED_PROMPTS:
                resp = requests.post(
                    url,
                    json={
                        "model": model_name,
                        "prompt": prompt,
                        "max_tokens": 1,
                        "temperature": 0.0,
                        "echo": True,
                        "logprobs": 1,
                        "return_tokens_as_token_ids": True,
                    },
                    timeout=180,
                )
                resp.raise_for_status()
                (choice,) = resp.json()["choices"]
                lp = choice["logprobs"]
                results[name] = {
                    "tokens": lp["tokens"],
                    "token_logprobs": lp["token_logprobs"],
                    "generated_token": choice["text"],
                }
    return results


def _summarize_diff(a: dict[str, dict], b: dict[str, dict]) -> dict:
    per_prompt: dict[str, dict] = {}
    all_diffs: list[float] = []
    for name in a:
        ta, tb = a[name]["tokens"], b[name]["tokens"]
        # Compare all prompt tokens (excluding the final generated token if they differ)
        n_prompt = min(len(ta), len(tb)) - 1
        assert ta[:n_prompt] == tb[:n_prompt], f"Tokenization mismatch on {name}"
        lpa = [x for x in a[name]["token_logprobs"][1:n_prompt] if x is not None]
        lpb = [x for x in b[name]["token_logprobs"][1:n_prompt] if x is not None]
        diffs = [abs(x - y) for x, y in zip(lpa, lpb, strict=True)]
        all_diffs.extend(diffs)
        per_prompt[name] = {
            "n_prompt_tokens": n_prompt,
            "max_abs_logprob_diff": max(diffs) if diffs else 0.0,
            "mean_abs_logprob_diff": float(np.mean(diffs)) if diffs else 0.0,
            "greedy_next_token_a": ta[-1],
            "greedy_next_token_b": tb[-1],
            "greedy_match": ta[-1] == tb[-1],
            "next_token_logprob_diff": (
                abs(float(a[name]["token_logprobs"][-1]) - float(b[name]["token_logprobs"][-1]))
                if ta[-1] == tb[-1]
                else math.nan
            ),
        }
    return {
        "overall_max_abs_logprob_diff": max(all_diffs) if all_diffs else 0.0,
        "overall_mean_abs_logprob_diff": float(np.mean(all_diffs)) if all_diffs else 0.0,
        "per_prompt": per_prompt,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        geom = ServingGeometry(
            tensor_parallel_size=1, data_parallel_size=GPU_COUNT, pipeline_parallel_size=1, gpus_per_task=GPU_COUNT
        )
        assert geom.pipeline_parallel_size == 1
        fake = {
            "p": {"tokens": ["t0", "t1", "t2", "t3"], "token_logprobs": [None, -1.0, -2.0, -0.5], "generated_token": "x"}
        }
        out = _summarize_diff(fake, fake)
        assert out["overall_max_abs_logprob_diff"] == 0.0
        print("LOCAL DRY-RUN OK:", json.dumps(out))
        return
    configure_coreweave_s3()
    logger.info("Scoring v9 schema-v1 F32 export: %s", V9_SCHEMA1_URI)
    res_v1 = _query_prompt_logprobs(V9_SCHEMA1_URI, "v9-schema1-f32")
    logger.info("Scoring v9 schema-v2 BF16 export: %s", V9_SCHEMA2_URI)
    res_v2 = _query_prompt_logprobs(V9_SCHEMA2_URI, "v9-schema2-bf16")
    summary = _summarize_diff(res_v1, res_v2)
    print("LOGPROB_DIFF_SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
