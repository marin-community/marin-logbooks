# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze and score matched LongBench v2 and GraphWalks preservation cohorts."""

import argparse
import asyncio
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from statistics import fmean

import httpx
import ijson
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from marin.inference.iris import remote_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.importers.evalchemy.long_context import official_tokenizer
from taskcompendium.importers.evalchemy.scorers.long_context import grade_graphwalks
from taskcompendium.importers.evalchemy.scorers.longbench_v2 import grade_longbench_v2
from taskcompendium.importers.longbench_v2 import LONGBENCH_V2_TOKEN_BUDGETS, longbench_v2_prompt
from transformers import AutoTokenizer

from experiments.evaluation.benchmarks.long_context import GRAPHWALKS_FILES, GRAPHWALKS_REVISION
from experiments.evaluation.benchmarks.longbench import LONGBENCH_V2_REVISION
from experiments.evaluation.campaigns.mrcr_evidence_probe.run import (
    MODEL_CONTEXT,
    REQUEST_PARALLELISM,
    REQUEST_TIMEOUT,
    SEED,
    TOKENIZER,
    TOKENIZER_REVISION,
    inference_config,
)
from experiments.evaluation.campaigns.mrcr_evidence_probe.run import (
    evaluate as evaluate_mrcr,
)
from experiments.evaluation.campaigns.mrcr_evidence_probe.run import (
    summarize as summarize_mrcr,
)
from experiments.evaluation.campaigns.mrcr_evidence_probe.run import (
    validate_inputs as validate_mrcr_inputs,
)

LONG_BENCH = "longbench-v2"
GRAPH_WALKS = "graphwalks"
LONG_BENCH_PER_CELL = 10
GRAPH_WALKS_PER_TYPE = 20
REPLY_TOKENS = {LONG_BENCH: 4096, GRAPH_WALKS: 8192}
CONTEXT_RESERVE = 64


def sample_key(source: str) -> bytes:
    return hashlib.sha256(f"mochi-selection-preservation-v1:{source}".encode()).digest()


def messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


def prompt_tokens(tokenizer, prompt: str, thinking: bool) -> int:
    return len(
        tokenizer.apply_chat_template(
            messages(prompt), add_generation_prompt=True, enable_thinking=thinking, return_dict=True
        )["input_ids"]
    )


def longbench_cohort(tokenizer) -> list[dict]:
    path = hf_hub_download("zai-org/LongBench-v2", "data.json", repo_type="dataset", revision=LONGBENCH_V2_REVISION)
    pools = defaultdict(list)
    with StoragePath(path).open("rb") as stream:
        for row in ijson.items(stream, "item"):
            pool = pools[(row["length"], row["difficulty"])]
            pool.append(row)
            pool.sort(key=lambda item: sample_key(item["_id"]))
            del pool[LONG_BENCH_PER_CELL:]
    official = official_tokenizer()
    budget = MODEL_CONTEXT - REPLY_TOKENS[LONG_BENCH] - CONTEXT_RESERVE
    result = []
    for (length, difficulty), rows in sorted(pools.items()):
        for row in rows:
            prompt = longbench_v2_prompt(row)
            count = prompt_tokens(tokenizer, prompt, False)
            if count > budget:
                ids = official.encode(prompt, disallowed_special=())
                for rung in reversed(LONGBENCH_V2_TOKEN_BUDGETS):
                    if rung >= len(ids):
                        continue
                    half = rung // 2
                    truncated = official.decode(ids[:half] + ids[-half:])
                    count = prompt_tokens(tokenizer, truncated, False)
                    if count <= budget:
                        prompt = truncated
                        break
                else:
                    raise ValueError(f"No LongBench truncation fits {row['_id']}")
            result.append(
                dict(
                    benchmark=LONG_BENCH,
                    source=row["_id"],
                    cell=f"{length}/{difficulty}",
                    prompt=prompt,
                    prompt_tokens=count,
                    expected=row["answer"],
                )
            )
    return result


def graphwalks_cohort(tokenizer) -> list[dict]:
    path = hf_hub_download("openai/graphwalks", GRAPHWALKS_FILES[0], repo_type="dataset", revision=GRAPHWALKS_REVISION)
    parquet = pq.ParquetFile(path)
    metadata = parquet.read(columns=["problem_type", "prompt_chars"]).to_pylist()
    indices = defaultdict(list)
    for index, row in enumerate(metadata):
        if row["prompt_chars"] <= 450_000:
            indices[row["problem_type"]].append(index)
    rank = {
        index: place
        for cell in indices.values()
        for place, index in enumerate(sorted(cell, key=lambda i: sample_key(str(i))))
    }
    candidates = defaultdict(list)
    prefix = 0
    for batch in parquet.iter_batches(batch_size=4, columns=["problem_type", "prompt", "answer_nodes"]):
        for row in batch.to_pylist():
            if prefix in rank and rank[prefix] < GRAPH_WALKS_PER_TYPE * 5:
                candidates[row["problem_type"]].append((rank[prefix], prefix, row))
            prefix += 1
    budget = MODEL_CONTEXT - REPLY_TOKENS[GRAPH_WALKS] - CONTEXT_RESERVE
    result = []
    for kind, rows in sorted(candidates.items()):
        before = len(result)
        for _, index, row in sorted(rows):
            count = prompt_tokens(tokenizer, row["prompt"], True)
            if count <= budget:
                result.append(
                    dict(
                        benchmark=GRAPH_WALKS,
                        source=f"{GRAPHWALKS_FILES[0]}:{index}",
                        cell=kind,
                        prompt=row["prompt"],
                        prompt_tokens=count,
                        expected=row["answer_nodes"],
                    )
                )
            if len(result) - before == GRAPH_WALKS_PER_TYPE:
                break
        if len(result) - before != GRAPH_WALKS_PER_TYPE:
            raise ValueError(f"Too few eligible GraphWalks inputs in {kind}")
    return result


def write_cohort(path: str) -> None:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    rows = [*longbench_cohort(tokenizer), *graphwalks_cohort(tokenizer)]
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    compressed = gzip.compress(data, mtime=0)
    StoragePath(path).write_bytes(compressed)
    print(dict(Counter((row["benchmark"], row["cell"]) for row in rows)), hashlib.sha256(compressed).hexdigest())


async def evaluate(model, cohort: list[dict]) -> list[dict]:
    limit = asyncio.Semaphore(REQUEST_PARALLELISM)
    endpoint = model.endpoint
    headers = {"Authorization": f"Bearer {endpoint.api_key}"} if endpoint.api_key else {}
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, headers=headers) as client:

        async def score(item: dict) -> dict:
            benchmark = item["benchmark"]
            is_graph = benchmark == GRAPH_WALKS
            async with limit:
                response = await client.post(
                    endpoint.base_url.rstrip("/") + "/chat/completions",
                    json={
                        "model": endpoint.model,
                        "messages": messages(item["prompt"]),
                        "temperature": 0,
                        "seed": SEED,
                        "max_tokens": REPLY_TOKENS[benchmark],
                        "chat_template_kwargs": {"enable_thinking": is_graph},
                    },
                )
                response.raise_for_status()
            record = response.json()
            (choice,) = record["choices"]
            message = choice["message"]
            answer = message.get("content") or ""
            scored_text = answer
            if is_graph:
                scored_text = "\n".join(part for part in (message.get("reasoning_content"), answer) if part)
                grade = grade_graphwalks(tuple(item["expected"]), scored_text)
            else:
                grade = grade_longbench_v2(item["expected"], answer)
            return {
                "benchmark": benchmark,
                "source": item["source"],
                "cell": item["cell"],
                "score": grade.reward,
                "finish": choice["finish_reason"],
                "scored_text": scored_text,
                "prompt_tokens": record["usage"]["prompt_tokens"],
            }

        rows = []
        requests = [asyncio.create_task(score(item)) for item in cohort]
        try:
            for result in asyncio.as_completed(requests):
                rows.append(await result)
                if len(rows) % 20 == 0:
                    print(f"Scored {len(rows)}/{len(cohort)} preservation requests", flush=True)
        finally:
            for request in requests:
                request.cancel()
            await asyncio.gather(*requests, return_exceptions=True)
        return sorted(rows, key=lambda row: (row["benchmark"], row["source"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--model-uri")
    parser.add_argument("--output")
    parser.add_argument("--mrcr-cohort")
    parser.add_argument("--model-manifest-sha256")
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.model_uri is None and args.output is None:
        write_cohort(args.cohort)
        return
    if not args.model_uri or not args.output:
        parser.error("--model-uri and --output must be supplied together")
    if bool(args.mrcr_cohort) != bool(args.model_manifest_sha256):
        parser.error("--mrcr-cohort and --model-manifest-sha256 must be supplied together")
    data = StoragePath(args.cohort).read_bytes()
    cohort = [json.loads(line) for line in gzip.decompress(data).splitlines()]
    root = StoragePath(args.output)
    mrcr_items = None
    if args.mrcr_cohort:
        mrcr_items, mrcr_digest = validate_mrcr_inputs(args.mrcr_cohort, args.model_uri, args.model_manifest_sha256)
    with remote_inference(inference_config(args.model_uri)) as session:
        session.wait_until_ready()
        rows = asyncio.run(evaluate(session.model, cohort))
        if mrcr_items is not None:
            mrcr_root = root / "mrcr"
            mrcr_rows = asyncio.run(evaluate_mrcr(session.model, mrcr_items, mrcr_root))
            mrcr_report = {"cohort_sha256": mrcr_digest, "conditions": summarize_mrcr(mrcr_items, mrcr_rows)}
            (mrcr_root / "summary.json").write_text(json.dumps(mrcr_report, indent=2))
    (root / "responses.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    stats = {
        benchmark: {
            "score": fmean(row["score"] for row in matched),
            "count": len(matched),
            "output_limit": sum(row["finish"] == "length" for row in matched),
        }
        for benchmark in REPLY_TOKENS
        if (matched := [row for row in rows if row["benchmark"] == benchmark])
    }
    report = dict(cohort_sha256=hashlib.sha256(data).hexdigest(), model_uri=args.model_uri, benchmarks=stats)
    (root / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
