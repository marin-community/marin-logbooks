# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sample a frozen Snowball with and without the gold answer, then score the lessons it writes as student text.

The inputs file holds rendered prompt token IDs, so the job needs only a tokenizer for the lessons.
Finished replies are uploaded in shards. A restarted job skips the replies that are already stored.
"""

import argparse
import contextlib
import gzip
import json
import logging
import re
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed

import fsspec
import requests
from marin.inference.backend import ModelSpec
from marin.inference.config import VllmEngineConfig, VllmLauncherType, VllmSource
from marin.inference.vllm_backend import VllmBackend
from rigging.filesystem.s3_compat import configure_coreweave_s3
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

MODEL_URI = "s3://<bucket>/models/open-athena--Grug-67B-A2B-Datakit-SFT-262K-2026.09.21"
MODEL_NAME = "snowball-sft"
STOP_TOKEN_IDS = [128001, 128009]
MAX_NEW_TOKENS = 32_000
MAX_MODEL_LEN = 36_864
SHARD_ROWS = 16
REQUEST_TIMEOUT = 6 * 3600
PASSES = 3


def visible_text(text: str) -> str | None:
    """Return the reply after the private thinking, without the lesson tags. None if the thinking never ended."""
    # Private thinking can quote the tags, so only the visible part counts.
    _, closed, visible = text.rpartition("<|end_think|>")
    # A reply in no-thinking mode, or after a closed prefix, is visible from the start.
    closed = closed or "<|start_think|>" not in text
    visible = re.sub(r"</?student_thinking>|<\|eot_id\|>", "", visible).strip()
    return visible if closed and visible else None


class Store:
    """Gzipped JSONL shards under one prefix."""

    def __init__(self, root: str):
        self.fs, self.root = fsspec.core.url_to_fs(root)

    def read(self, kind: str) -> list[dict]:
        paths = self.fs.glob(f"{self.root}/{kind}/*.jsonl.gz")
        return [json.loads(line) for p in paths for line in gzip.decompress(self.fs.cat_file(p)).splitlines()]

    def write(self, kind: str, rows: list[dict]) -> None:
        self.fs.makedirs(f"{self.root}/{kind}", exist_ok=True)
        body = "".join(json.dumps(row) + "\n" for row in rows).encode()
        self.fs.pipe_file(f"{self.root}/{kind}/{time.time_ns()}.jsonl.gz", gzip.compress(body))


def complete(url: str, prompt: list[int], *, model: str = MODEL_NAME, **options) -> dict:
    body = {"model": model, "prompt": prompt, "add_special_tokens": False, "return_token_ids": True, **options}
    response = requests.post(f"{url}/completions", json=body, timeout=(30, REQUEST_TIMEOUT))
    if not response.ok:
        raise RuntimeError(f"vLLM returned {response.status_code}: {response.text[:500]}")
    (choice,) = response.json()["choices"]
    return choice


def generate(url: str, request: dict, *, model: str = MODEL_NAME) -> dict:
    started = time.time()
    choice = complete(
        url,
        request["prompt_token_ids"],
        model=model,
        max_tokens=request.get("max_tokens", MAX_NEW_TOKENS),
        temperature=request["temperature"],
        top_p=request["top_p"],
        seed=request["seed"],
        stop_token_ids=STOP_TOKEN_IDS,
        skip_special_tokens=False,
    )
    kept = {key: value for key, value in request.items() if key != "prompt_token_ids"}
    return {
        **kept,
        "response_token_ids": choice["token_ids"],
        "finish_reason": choice["finish_reason"],
        "started": started,
        "finished": time.time(),
    }


def score(url: str, item: dict) -> dict:
    """Score reply tokens under the student prompt; keep each token's logprob and the top token's logprob."""
    prompt, reply = item["prompt_token_ids"], item["reply_token_ids"]
    started = time.time()
    rows = complete(url, prompt + reply, max_tokens=1, temperature=0.0, prompt_logprobs=1)["prompt_logprobs"]
    if len(rows) != len(prompt) + len(reply):
        raise ValueError(f"{item['key']}: expected {len(prompt) + len(reply)} scored positions, got {len(rows)}")
    actual, top = [], []
    for token, candidates in zip(reply, rows[len(prompt) :], strict=True):
        actual.append(round(candidates[str(token)]["logprob"], 4))
        top.append(round(max(value["logprob"] for value in candidates.values()), 4))
    return {
        "key": item["key"],
        "reply_token_ids": reply,
        "logprob": actual,
        "top_logprob": top,
        "started": started,
        "finished": time.time(),
    }


def run_pass(store: Store, kind: str, function, url: str, items: list[dict], workers: int, check_alive) -> list[str]:
    """Run the items that are not stored yet and return the keys that failed. Finished rows are always stored."""
    done = {row["key"] for row in store.read(kind)}
    todo = [item for item in items if item["key"] not in done]
    logger.info("%s: %d stored, %d to run", kind, len(done), len(todo))
    started, buffer, tokens, failures = time.time(), [], 0, []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(function, url, item): item["key"] for item in todo}
        for count, future in enumerate(as_completed(futures), 1):
            try:
                row = future.result()
            except (requests.RequestException, RuntimeError, ValueError, KeyError) as error:
                check_alive()
                failures.append(futures[future])
                logger.error("%s %s failed: %r", kind, futures[future], error)
                continue
            buffer.append(row)
            tokens += len(row.get("response_token_ids") or row["reply_token_ids"])
            if len(buffer) >= SHARD_ROWS:
                store.write(kind, buffer)
                buffer = []
                rate = tokens / (time.time() - started)
                logger.info("%s: %d/%d done, %d tokens, %.0f tokens/s", kind, count, len(todo), tokens, rate)
    if buffer:
        store.write(kind, buffer)
    logger.info("%s finished: %d tokens in %.0f s, %d failed", kind, tokens, time.time() - started, len(failures))
    return failures


def run_all(store: Store, kind: str, function, url: str, items: list[dict], workers: int, check_alive) -> None:
    for _ in range(PASSES):
        failures = run_pass(store, kind, function, url, items, workers, check_alive)
        if not failures:
            return
    raise RuntimeError(f"{len(failures)} {kind} requests failed {PASSES} times: {failures[:5]}")


def model_tokenizer():
    """Load the tokenizer that ships with the weights."""
    fs, root = fsspec.core.url_to_fs(MODEL_URI)
    with tempfile.TemporaryDirectory() as folder:
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            fs.get_file(f"{root}/{name}", f"{folder}/{name}")
        return AutoTokenizer.from_pretrained(folder)


def prompt_field(arm: str) -> str:
    return f"{'student' if arm == 'plain' else arm}_prompt_token_ids"


def resolve_requests(inputs: dict) -> list[dict]:
    """Add the shared sampling settings and the arm's prompt to each request."""
    tasks = {task["task_id"]: task for task in inputs["tasks"]}
    return [
        {
            **inputs["sampling"],
            **request,
            "prompt_token_ids": request.get("prompt_token_ids")
            or tasks[request["task_id"]][prompt_field(request["arm"])],
        }
        for request in inputs["requests"]
    ]


def scoring_items(tokenizer, tasks: dict[str, dict], generations: list[dict], plain_limit: int) -> list[dict]:
    """Score each lesson as private thinking, after empty thinking, and in no-thinking mode."""
    items, plain = [], 0
    for row in sorted(generations, key=lambda row: row["key"]):
        if row["arm"] == "plain":
            if plain >= plain_limit:
                continue
            plain += 1
            replies = {"plain": row["response_token_ids"]}
        else:
            lesson = visible_text(tokenizer.decode(row["response_token_ids"], skip_special_tokens=False))
            if lesson is None or row["finish_reason"] != "stop":
                continue
            texts = {
                "think": f"<|start_think|>{lesson}<|end_think|>",
                "visible": f"<|start_think|><|end_think|>{lesson}<|eot_id|>",
                "nothink": f"{lesson}<|eot_id|>",
            }
            replies = {name: tokenizer.encode(text, add_special_tokens=False) for name, text in texts.items()}
        task = tasks[row["task_id"]]
        for channel, reply in replies.items():
            prompt = task["student_nothink_prompt_token_ids" if channel == "nothink" else "student_prompt_token_ids"]
            if len(prompt) + len(reply) < MAX_MODEL_LEN:
                items.append({"key": f"{row['key']}|{channel}", "prompt_token_ids": prompt, "reply_token_ids": reply})
    return items


@contextlib.contextmanager
def snowball_server(weights: str = MODEL_URI) -> Iterator[tuple[str, object]]:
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
                "--model-loader-extra-config",
                '{"distributed":true}',
                "--attention-backend",
                "FLASH_ATTN",
                # The remaining memory holds full-vocabulary logits when prompt logprobs are computed.
                "--gpu-memory-utilization",
                "0.75",
            ),
        )
    )
    spec = ModelSpec(
        weights=weights,
        api_model=MODEL_NAME,
        num_chips=8,
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        chat_template_content=None,
    )
    with backend.start(spec) as environment:
        environment.wait_until_ready()
        yield environment.server_url, environment.check_alive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, help="Path or S3 URI, optionally gzipped.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", help="Local tokenizer folder. Defaults to the one stored with the weights.")
    parser.add_argument("--server-url", help="Use a running server instead of starting vLLM.")
    parser.add_argument("--workers", type=int, default=1024)
    parser.add_argument("--plain-scored", type=int, default=64)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    if args.output.startswith("s3://"):
        configure_coreweave_s3()
    with fsspec.open(args.inputs, "rt", compression="infer") as f:
        inputs = json.load(f)
    tasks = {task["task_id"]: task for task in inputs["tasks"]}
    requests_ = resolve_requests(inputs)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer) if args.tokenizer else model_tokenizer()
    store = Store(args.output)
    server = contextlib.nullcontext((args.server_url, lambda: None)) if args.server_url else snowball_server()
    with server as (url, check_alive):
        # One short scoring call first, so a broken scoring path fails before the long sampling phase.
        first = inputs["tasks"][0]["student_prompt_token_ids"]
        score(url, {"key": "preflight", "prompt_token_ids": first[:-8], "reply_token_ids": first[-8:]})
        run_all(store, "generations", generate, url, requests_, args.workers, check_alive)
        items = scoring_items(tokenizer, tasks, store.read("generations"), args.plain_scored)
        run_all(store, "scores", score, url, items, 32, check_alive)
    logger.info("STEP0 COMPLETE")


if __name__ == "__main__":
    main()
