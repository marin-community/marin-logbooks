# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the author's HealthBench rubric flow on the published stratified student subset."""

import asyncio
import hashlib
import importlib
import json
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from marin.evaluation.runner import _local_endpoint_session
from marin.inference.types import OpenAIEndpoint
from phase3_imo import (
    AUTHOR,
    author_checkout,
    chat,
    judge,
    model_id,
    phase3_eval_args,
    serving,
    serving_candidate,
    source_bytes,
    wait_for_inputs,
    wait_for_root,
)
from phase3_inputs import ROOT
from phase3_stage_judge import JUDGE_REVISION
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

SOURCE = "https://openaipublic.blob.core.windows.net/simple-evals/healthbench/2025-05-07-06-14-12_oss_eval.jsonl"
SOURCE_SHA = "e99dd3c6372c10d6fcc5e385c5fae69d0dd40392dae56836ef9493ae324ecd2f"
STAGED_SOURCE = StoragePath(ROOT) / f"eval-inputs/healthbench/{SOURCE_SHA}.jsonl"
STAGE_ROOT = "phase3-stage-healthbench-v1"
SUBSET_SIZE = 1000
CONCURRENCY = 32


def verify_source(source: bytes) -> bytes:
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA:
        raise ValueError("HealthBench source digest differs from the official release")
    return source


def stage_source() -> None:
    configure_coreweave_s3()
    STAGED_SOURCE.write_bytes(verify_source(source_bytes(SOURCE)))
    print(json.dumps({"source": str(STAGED_SOURCE), "sha256": SOURCE_SHA}), flush=True)


def selected_items(source: bytes) -> tuple[dict, dict, dict]:
    subset = importlib.import_module("subset")
    source = verify_source(source)
    items = {row["prompt_id"]: row for row in map(json.loads, source.splitlines())}
    if len(items) != 5000:
        raise ValueError("Expected 5000 unique official HealthBench items")
    strata = subset.strata(items)
    sizes = {name: len(ids) for name, ids in strata.items()}
    selected = subset.draw(strata, subset.allocate(sizes, SUBSET_SIZE), random.Random(subset.SUBSET_SEED))
    return items, selected, sizes


async def evaluate(
    root: StoragePath, solver: OpenAIEndpoint, grader: OpenAIEndpoint, cohort: tuple[dict, dict, dict]
) -> None:
    grading = importlib.import_module("grading")
    hbeval = importlib.import_module("hbeval")
    items, selected, sizes = cohort
    slots = asyncio.Semaphore(CONCURRENCY)
    async with httpx.AsyncClient(timeout=7200, limits=httpx.Limits(max_connections=CONCURRENCY)) as http:

        async def attempt(task: str) -> tuple[str, float | None]:
            async with slots:
                key = hashlib.sha256(task.encode()).hexdigest()
                result = conditional_object(str(root / f"trials/{key}.json"))
                if prior := await asyncio.to_thread(result.read):
                    return task, json.loads(prior.data)["score"]
                entry = items[task]
                completion = None
                try:
                    completion = await chat(http, solver, entry["prompt"], hbeval.MODELS["marinsft"]["body"])
                    response = completion["choices"][0]["message"].get("content") or ""
                    rubrics = entry["rubrics"]
                    grades = []
                    for rubric in rubrics:
                        prompt = grading.grader_prompt(entry["prompt"], response, grading.rubric_str(rubric))
                        body = grading.judge_body(prompt)
                        messages = body.pop("messages")
                        for _ in range(grading.BAD_JSON_TRIES):
                            judged = await chat(http, grader, messages, body)
                            verdict = grading.parse_grade(judged["choices"][0]["message"].get("content"))
                            if verdict is not None:
                                grades.append(verdict)
                                break
                        else:
                            return task, None
                    score = grading.item_score(rubrics, grades)
                    reason = completion["choices"][0]["finish_reason"]
                except httpx.HTTPStatusError as exc:
                    message = exc.response.text.lower()
                    if completion is None and exc.response.status_code == 400 and "context" in message:
                        reason, score = "ContextLengthExceededError", 0.0
                    else:
                        print(f"HTTP {exc.response.status_code} for HealthBench item {key}", flush=True)
                        return task, None
                except httpx.TransportError as exc:
                    print(f"{type(exc).__name__} for HealthBench item {key}", flush=True)
                    return task, None
                payload = {"id": task, "score": score, "finish_reason": reason}
                if score is not None:
                    await asyncio.to_thread(result.write, json.dumps(payload).encode(), expected_version=None)
                return task, score

        scores = dict(await asyncio.gather(*(attempt(task) for tasks in selected.values() for task in tasks)))
    scored = {name: [scores[key] for key in keys if scores[key] is not None] for name, keys in selected.items()}
    count = sum(map(len, scored.values()))
    report = {
        "author_revision": AUTHOR,
        "source_sha256": SOURCE_SHA,
        "judge_revision": JUDGE_REVISION,
        "stratum_assigned": {name: len(keys) for name, keys in selected.items()},
        "stratum_scored": {name: len(values) for name, values in scored.items()},
        "assigned": SUBSET_SIZE,
        "scored": count,
        "stratified_score": None,
    }
    if all(scored.values()):
        mean = sum(sizes[name] * sum(values) / len(values) for name, values in scored.items()) / sum(sizes.values())
        report["stratified_score"] = max(0.0, min(1.0, mean))
    print(json.dumps(report), flush=True)
    if count * 10 < SUBSET_SIZE * 9:
        raise ValueError("HealthBench results remain below scored coverage")
    conditional_object(str(root / "seal.json")).write(json.dumps(report).encode(), expected_version=None)


def main() -> None:
    args = phase3_eval_args(__doc__)
    configure_coreweave_s3()
    wait_for_inputs(args.arm, args.size)
    identity = model_id(args.arm, args.size)
    imo_version = "eos-v2" if args.eos_repaired else "v3"
    if args.eos_repaired and args.arm == "pooled" and args.size == "31623":
        imo_version = "eos-v4"
    elif args.eos_repaired and (
        (args.arm == "pooled" and args.size == "max")
        or (args.arm == "deepswe" and args.size == "max")
    ):
        imo_version = "eos-v3"
    wait_for_root(f"phase3-eval-{identity}-imo-{imo_version}", require_success=False)
    if args.eos_repaired:
        wait_for_root(STAGE_ROOT)
    cohort = args.arm if args.size == "1000" else identity
    records = "evals-eos-v1" if args.eos_repaired else "evals-v1"
    root = StoragePath(ROOT) / f"{records}/healthbench/{cohort}"
    probe = root / "probe.json" if args.eos_repaired else None
    with TemporaryDirectory(prefix="sftscale134-healthbench-") as temp, author_checkout(Path(temp)) as checkout:
        sys.path.insert(0, str(checkout / "m5/healthbench/eval"))
        selected = selected_items(STAGED_SOURCE.read_bytes() if args.eos_repaired else source_bytes(SOURCE))
        with serving_candidate(args.arm, args.size, probe) as solver, serving(judge(), "H100x1") as grader:
            asyncio.run(evaluate(root, solver, _local_endpoint_session(grader).model.endpoint, selected))


if __name__ == "__main__":
    if sys.argv[1:] == ["stage-source"]:
        stage_source()
    else:
        main()
