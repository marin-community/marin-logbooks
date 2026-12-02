# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one inference-only, paired MRCR diagnostic against an immutable export."""

import argparse
import asyncio
import gzip
import hashlib
import json
import logging
from collections import Counter
from dataclasses import asdict
from random import Random
from statistics import fmean

import httpx
from fray.types import ResourceConfig, create_environment
from iris.cluster.setup_scripts import default_setup_script
from iris.rpc import job_pb2
from marin.inference.config import (
    IrisConfig,
    RemoteInferenceConfig,
    ServedModelConfig,
    ServingGeometry,
    VllmEngineConfig,
    VllmLauncherType,
    VllmSource,
)
from marin.inference.iris import remote_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Duration
from taskcompendium.importers.evalchemy.scorers.long_context import grade_nonce_similarity
from transformers import AutoTokenizer

LOGGER = logging.getLogger(__name__)
TOKENIZER = "marin-community/marin-tokenizer-tools"
TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
MODEL_NAME = "mochi-rl-shape1-744-step50"
MODEL_CONTEXT = 73728
OUTPUT_TOKENS = 4096
SEED = 20261202
CONDITIONS = ("full", "needles_only", "copy_control")
ITEMS = 120
REQUEST_PARALLELISM = 16
REQUEST_TIMEOUT = 600
SERVE_SECONDS = 3600
GEOMETRY = ServingGeometry(tensor_parallel_size=1, data_parallel_size=16, pipeline_parallel_size=1, gpus_per_task=4)
JSON_OPTIONS = {"ensure_ascii": False, "allow_nan": False}


def inference_config(model_uri: str) -> RemoteInferenceConfig:
    compilation = {
        "mode": 3,
        "cudagraph_mode": "PIECEWISE",
        "splitting_ops": [
            "vllm::unified_attention_with_output",
            "vllm::unified_kv_cache_update",
            "vllm::grug_moe_short_conv",
        ],
    }
    loader = {"distributed": False, "concurrency": 4, "memory_limit": 8589934592}
    return RemoteInferenceConfig(
        model=ServedModelConfig(
            weights=model_uri,
            api_model=MODEL_NAME,
            tokenizer=TOKENIZER,
            tokenizer_revision=TOKENIZER_REVISION,
            tensor_parallel_size=GEOMETRY.tensor_parallel_size,
            max_model_len=MODEL_CONTEXT,
        ),
        engine=VllmEngineConfig(
            launcher=VllmLauncherType.CUDA,
            source=VllmSource.MARIN_FORK,
            max_num_batched_tokens=2048,
            max_num_seqs=32,
            extra_args=(
                "--enable-expert-parallel",
                "--gpu-memory-utilization",
                "0.9",
                "--attention-backend",
                "FLASHINFER",
                "--moe-backend",
                "triton",
                "--model-loader-extra-config",
                json.dumps(loader),
                "--compilation-config",
                json.dumps(compilation),
                "--reasoning-parser",
                "grug_multi_think",
                "--reasoning-parser-plugin",
                "experiments/evaluation/campaigns/mrcr_evidence_probe/grug_multi_think.py",
            ),
        ),
        iris=IrisConfig(
            worker_resources=ResourceConfig.with_gpu(
                "GB200",
                count=GEOMETRY.gpus_per_task,
                replicas=GEOMETRY.task_count,
                cpu=96,
                ram="256GiB",
                disk="256GB",
            ),
            worker_environment=create_environment(
                setup_scripts=[default_setup_script(packages=["marin-core"])],
                env_vars={
                    "NCCL_NET": "IB",
                    "NCCL_IB_DISABLE": "0",
                    "NCCL_IB_HCA": "ibp",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                },
            ),
            task_timeout=Duration.from_seconds(SERVE_SECONDS),
            serving_geometry=GEOMETRY,
            endpoint_ready_timeout_seconds=2700,
            priority=job_pb2.PRIORITY_BAND_BATCH,
            max_retries_failure=0,
            max_retries_preemption=0,
        ),
    )


def validate_inputs(cohort: str, model_uri: str, manifest_sha256: str) -> tuple[list[dict], str]:
    manifest = (StoragePath(model_uri) / ".marinskyrl-model-manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != manifest_sha256:
        raise ValueError("Model manifest has changed")
    compressed = StoragePath(cohort).read_bytes()
    items = [json.loads(line) for line in gzip.decompress(compressed).splitlines()]
    if len(items) != ITEMS or len({item["source"] for item in items}) != ITEMS:
        raise ValueError("Expected 120 distinct paired items")
    if set(Counter((x["nominal_bin"], x["needles"]) for x in items).values()) != {20}:
        raise ValueError("Expected 20 examples in each length and needle-count cell")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION, trust_remote_code=False)
    for item in items:
        if set(item["messages"]) != set(CONDITIONS):
            raise ValueError(f"Incomplete controls for {item['source']}")
        item["prompt_tokens"] = {}
        for name, messages in item["messages"].items():
            for message in messages:
                if message["role"] == "assistant":
                    message["reasoning_content"] = ""
            tokens = tokenizer.apply_chat_template(
                messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False
            )
            item["prompt_tokens"][name] = len(tokens)
            if len(tokens) + OUTPUT_TOKENS > MODEL_CONTEXT:
                raise ValueError(f"{item['source']} {name} exceeds the served context")
    return items, hashlib.sha256(compressed).hexdigest()


def score_reply(item: dict, condition: str, completion: dict) -> dict:
    (choice,) = completion["choices"]
    message = choice["message"]
    answer = (message.get("content") or "").replace("\r\n", "\n").replace("\r", "\n")
    nonce, gold = item["gold"]["random_string_to_prepend"], item["gold"]["answer"]
    grade = grade_nonce_similarity(gold, nonce, answer)
    body = answer.lstrip().removeprefix(nonce)
    alternatives = [m["content"] for m in item["messages"]["needles_only"] if m["role"] == "assistant"]
    return {
        "source": item["source"],
        "condition": condition,
        "nominal_bin": item["nominal_bin"],
        "needles": item["needles"],
        "target_ordinal": item["target_ordinal"],
        "score": grade.reward,
        "prefix": answer.lstrip().startswith(nonce),
        "wrong_turn_exact": body != gold.removeprefix(nonce) and body in alternatives,
        "finish": choice["finish_reason"],
        "usage": completion["usage"],
        "answer": answer,
    }


async def evaluate(model, items: list[dict], output: StoragePath) -> list[dict]:
    pending = asyncio.Semaphore(REQUEST_PARALLELISM)
    base_url = model.endpoint.base_url.rstrip("/")
    api_key = model.endpoint.api_key
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    results = []
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, headers=headers) as client:

        async def generate(item: dict, condition: str) -> dict:
            async with pending:
                response = await client.post(
                    f"{base_url}/chat/completions",
                    json={
                        "model": model.endpoint.model,
                        "messages": item["messages"][condition],
                        "chat_template_kwargs": {"enable_thinking": False},
                        "temperature": 0,
                        "seed": SEED,
                        "max_tokens": OUTPUT_TOKENS,
                        "stream": False,
                    },
                )
                response.raise_for_status()
                return score_reply(item, condition, response.json())

        requests = [asyncio.create_task(generate(item, condition)) for item in items for condition in CONDITIONS]
        try:
            for future in asyncio.as_completed(requests):
                results.append(await future)
                if len(results) % 30 == 0:
                    LOGGER.info("Scored %s/%s requests", len(results), len(requests))
        finally:
            for future in requests:
                future.cancel()
            await asyncio.gather(*requests, return_exceptions=True)
            (output / "responses.jsonl").write_text("".join(json.dumps(row, **JSON_OPTIONS) + "\n" for row in results))
    return results


def paired_interval(deltas: list[float]) -> list[float]:
    rng = Random(SEED)
    samples = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(10000))
    return [samples[249], samples[9749]]


def summarize(items: list[dict], rows: list[dict]) -> dict:
    by_condition = {
        condition: {row["source"]: row for row in rows if row["condition"] == condition} for condition in CONDITIONS
    }
    sources = {item["source"] for item in items}
    if len(rows) != len(sources) * len(CONDITIONS) or any(
        condition_rows.keys() != sources for condition_rows in by_condition.values()
    ):
        raise ValueError("Missing or duplicate result for the paired cohort")
    stable_sources = sorted(sources)
    out = {}
    for condition, condition_rows in by_condition.items():
        values = list(condition_rows.values())
        out[condition] = {
            "score": fmean(row["score"] for row in values),
            "scored": len(values),
            "prefix_hits": sum(row["prefix"] for row in values),
            "wrong_turn_exact": sum(row["wrong_turn_exact"] for row in values),
            "output_cap_hits": sum(row["finish"] == "length" for row in values),
            "max_rendered_prompt_tokens": max(row["usage"]["prompt_tokens"] for row in values),
            "by_bin": {
                upper: fmean(row["score"] for row in values if row["nominal_bin"] == upper)
                for upper in sorted({row["nominal_bin"] for row in values})
            },
        }
        if condition != "full":
            delta = [
                condition_rows[source]["score"] - by_condition["full"][source]["score"] for source in stable_sources
            ]
            out[condition]["delta_vs_full"] = fmean(delta)
            out[condition]["paired_item_95ci"] = paired_interval(delta)
    for archived in ("archived_sft", "archived_qwen"):
        out[archived] = {"score": fmean(item[archived]["final_only"] for item in items), "scored": len(items)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--model-uri", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    config = inference_config(args.model_uri)
    items, cohort_digest = validate_inputs(args.cohort, args.model_uri, args.manifest_sha256)
    metadata = {
        "cohort_sha256": cohort_digest,
        "model_manifest_sha256": args.manifest_sha256,
        "model_uri": args.model_uri,
        "geometry": asdict(GEOMETRY),
        "tokenizer_revision": TOKENIZER_REVISION,
        "max_model_len": MODEL_CONTEXT,
        "max_output_tokens": OUTPUT_TOKENS,
        "temperature": 0,
        "seed": SEED,
        "size": len(items),
        "prompt_tokens_max": {
            condition: max(item["prompt_tokens"][condition] for item in items) for condition in CONDITIONS
        },
    }
    LOGGER.info("Probe input and serving plan %s", json.dumps(metadata))
    if args.plan:
        return
    output = StoragePath(args.output)
    (output / "plan.json").write_text(json.dumps(metadata, indent=2))
    with remote_inference(config) as session:
        session.wait_until_ready()
        LOGGER.info("Serving jobs %s", [str(job.job_id) for job in session.jobs])
        results = asyncio.run(evaluate(session.model, items, output))
    report = {**metadata, "conditions": summarize(items, results)}
    (output / "summary.json").write_text(json.dumps(report, indent=2, **JSON_OPTIONS))
    LOGGER.info("Probe summary %s", json.dumps(report))


if __name__ == "__main__":
    main()
