# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Check Snowball generations and paired scoring on regression training examples."""

import argparse
import json
import logging
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fsspec
import requests
from marin.inference.backend import ModelSpec
from marin.inference.config import VllmEngineConfig, VllmLauncherType, VllmSource
from marin.inference.vllm_backend import VllmBackend
from rigging.filesystem.s3_compat import configure_coreweave_s3
from transformers import AutoTokenizer

from experiments.post_training.pedagogical_rl.regression import (
    END_THINK,
    LEAK,
    THINK,
    WINDOW,
    Example,
    dataset,
    lesson,
    prediction,
    reachability,
)
from experiments.post_training.pedagogical_rl.snowball import CONTEXT, MAX_NEW, MODEL, NAME, prompt

LOG = logging.getLogger(__name__)


def tokenizer_for(weights: str):
    fs, root = fsspec.core.url_to_fs(weights)
    with tempfile.TemporaryDirectory() as directory:
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            fs.get_file(f"{root}/{name}", str(Path(directory) / name))
        return AutoTokenizer.from_pretrained(directory)


def completion(url: str, tokens: list[int], **options) -> dict:
    request = dict(model=NAME, prompt=tokens, add_special_tokens=False, return_token_ids=True, **options)
    response = requests.post(f"{url}/completions", json=request, timeout=(20, 5400))
    if not response.ok:
        raise RuntimeError(f"Completion failed with {response.status_code}: {response.text[:400]}")
    (choice,) = response.json()["choices"]
    return choice


def logprobs(url: str, prefix: list[int], tokens: list[int]) -> list[float]:
    choice = completion(url, prefix + tokens, max_tokens=1, temperature=0, prompt_logprobs=1)
    positions = choice["prompt_logprobs"][len(prefix) :]
    return [row[str(token)]["logprob"] for token, row in zip(tokens, positions, strict=True)]


def decode(
    url: str, tokenizer, prefix: list[int], seed: int, budget: int, limit: int, temperature: float
) -> tuple[list[int], str, bool, str]:
    assert len(prefix) + limit <= CONTEXT
    options = dict(
        temperature=temperature,
        top_p=0.95 if temperature else 1.0,
        seed=seed,
        stop_token_ids=[128001, 128009],
        skip_special_tokens=False,
    )
    choice = completion(url, prefix, max_tokens=budget or limit, **options)
    ids = choice["token_ids"]
    forced = False
    close = tokenizer.convert_tokens_to_ids(END_THINK)
    if 0 < budget < limit and choice["finish_reason"] == "length":
        if tokenizer.convert_tokens_to_ids(THINK) in ids and close not in ids:
            forced = True
            ids.append(close)
        choice = completion(url, prefix + ids, max_tokens=limit - len(ids), **options)
        ids.extend(choice["token_ids"])
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    finish = choice["finish_reason"]
    return ids, text, forced, finish


def sample(url: str, tokenizer, example: Example, role: str, seed: int, budget: int, method: str) -> dict:
    teacher = role == "teacher"
    task = example.privileged() if method == "privileged" else example.teacher() if teacher else example.student()
    prefix = prompt(tokenizer, task, thinking=budget != 0)
    ids, text, forced, finish = decode(url, tokenizer, prefix, seed, budget, MAX_NEW, 0.9 if teacher else 0.0)
    close = tokenizer.convert_tokens_to_ids(END_THINK)
    result = {
        "id": example.id,
        "role": role,
        "budget": budget,
        "forced": forced,
        "end_think": ids.index(close) if close in ids else None,
        "lesson_tags": "<student_thinking>" in text.rpartition(END_THINK)[2],
        "seed": seed,
        "finish": finish,
        "tokens": len(ids),
        "complete_thinking": THINK in text and END_THINK in text,
        "gold": example.score,
        "score": prediction(text, finish),
        "leak": bool(LEAK.search(text)),
    }
    demo = lesson(text, finish, method=method) if teacher else None
    if demo:
        tokens = tokenizer.encode(demo.reasoning, add_special_tokens=False)
        result["reasoning_tokens"] = len(tokens)
        if len(tokens) >= WINDOW:
            start = tokenizer.encode(THINK, add_special_tokens=False)
            plain, informed = [
                logprobs(url, prompt(tokenizer, context) + start, tokens)
                for context in (example.student(), example.privileged())
            ]
            result["reachability"] = reachability(plain, informed)
    LOG.info("result %s", json.dumps(result))
    return {**result, "ids": ids}


def serve(weights: str, tokenizer):
    backend = VllmBackend(
        VllmEngineConfig(
            launcher=VllmLauncherType.CUDA,
            source=VllmSource.MARIN_FORK,
            max_num_batched_tokens=8192,
            max_num_seqs=128,
            startup_timeout_seconds=3600,
            extra_args=(
                "--data-parallel-size",
                "8",
                "--enable-expert-parallel",
                "--attention-backend",
                "FLASH_ATTN",
                "--gpu-memory-utilization",
                "0.75",
            ),
        )
    )
    spec = ModelSpec(
        weights=weights,
        api_model=NAME,
        num_chips=8,
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=CONTEXT,
        chat_template_content=tokenizer.chat_template,
    )
    return backend.start(spec)


def run(output: str, mode: str, seed: int, thinking_budget: int, *, weights: str = MODEL) -> None:
    configure_coreweave_s3()
    train, test = dataset()
    tokenizer = tokenizer_for(weights)
    if mode in ("probe", "budget"):
        tasks = [(train[i], role) for i in range(0, 300, 15) for role in ("teacher", "student")]
    elif mode in ("base", "direct", "student"):
        tasks = [(row, "student") for row in test]
    else:
        tasks = [(row, "teacher") for row in train]
    budgets = [0, 2048, 8192] if mode == "budget" else [thinking_budget]
    fs, root = fsspec.core.url_to_fs(output)
    if fs.exists(root):
        raise FileExistsError(output)
    with serve(weights, tokenizer) as server:
        server.wait_until_ready()
        with ThreadPoolExecutor(max_workers=256) as pool:
            futures = [
                pool.submit(sample, server.server_url, tokenizer, row, role, seed + i, budget, mode)
                for budget in budgets
                for i, (row, role) in enumerate(tasks)
            ]
            for i, future in enumerate(as_completed(futures), 1):
                record = future.result()
                fs.pipe_file(
                    f"{root}/{record['budget']}-{record['role']}-{record['id']}.json", json.dumps(record).encode()
                )
                if i % 20 == 0:
                    LOG.info("Stored %d/%d", i, len(futures))
    fs.pipe_file(
        f"{root}/complete.json",
        json.dumps({"mode": mode, "count": len(futures), "seed": seed, "budgets": budgets}).encode(),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["budget", "probe", "base", "untrained", "privileged"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--thinking-budget", type=int, default=MAX_NEW)
    args = parser.parse_args()
    if not 0 <= args.thinking_budget <= MAX_NEW - 2 and args.thinking_budget != MAX_NEW:
        parser.error("Invalid private token limit")
    run(args.output, args.mode, args.seed, args.thinking_budget)
