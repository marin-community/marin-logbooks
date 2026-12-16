# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the pinned author's IMO generation and verdict protocol on Iris inference."""

import argparse
import asyncio
import csv
import hashlib
import importlib
import io
import json
import math
import os
import sys
import tarfile
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import httpx
from eos_probe import check_eos_metadata, verify_eos
from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import ModelConfig, load_model_config
from marin.evaluation.runner import _local_endpoint_session
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.config import ObjectStoreLoadMode
from marin.inference.iris import RemoteInferenceSession, remote_inference
from marin.inference.types import OpenAIEndpoint
from phase3_inputs import ROOT
from phase3_stage_judge import JUDGE_REPO, JUDGE_REVISION, JUDGE_ROOT
from phase3_train import DOSES
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.evaluation.benchmarks.imobench import ANSWERBENCH_SHA256, PROOFBENCH_SHA256, SUPERHUMAN_REVISION
from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from experiments.post_training.sft_scaling import INPUTS

LANE = Path(__file__).parent
AUTHOR = "31f8d8475fda8559be711f5179efbbb3e3b3acb6"
SUPER_REPO = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"
SUPER_REVISION = "82d93699acd3be9e4617c53360fe5b3f5dbeb1b3"
JUDGE_ARM = "qwen38-27b-medium-pin"
CONTEXT = 131_072
CONCURRENCY = 32


def source_bytes(url: str) -> bytes:
    with urlopen(url, timeout=120) as stream:
        return stream.read()


@contextmanager
def author_checkout(directory: Path) -> Iterator[Path]:
    """Make the pinned public source tree available for the duration of an evaluation."""
    archive_url = f"https://codeload.github.com/rdolmedo/aai-open/tar.gz/{AUTHOR}"
    with tarfile.open(fileobj=io.BytesIO(source_bytes(archive_url))) as archive:
        archive.extractall(directory, filter="data")
    source = directory / f"aai-open-{AUTHOR}"
    sys.path.insert(0, str(source))
    try:
        yield source
    finally:
        sys.path.remove(str(source))


def rows(name: str, expected_hash: str) -> list[dict]:
    url = f"https://raw.githubusercontent.com/google-deepmind/superhuman/{SUPERHUMAN_REVISION}/imobench/{name}_v2.csv"
    payload = source_bytes(url)
    if hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError(f"IMO source hash differs: {url}")
    return list(csv.DictReader(io.StringIO(payload.decode())))


def wait_for_root(name: str, *, require_success: bool = True) -> None:
    context = iris_ctx()
    assert context.job_id is not None and context.client is not None
    job = JobName.from_wire(f"/{context.job_id.user}/sftscale134-{name}")
    print(f"Waiting for {job}", flush=True)
    context.client.job(job).wait(timeout=math.inf, raise_on_failure=require_success)


def model_id(arm: str, size: str) -> str:
    return arm if arm == "base" else f"{arm}-n{size}"


def wait_for_inputs(arm: str, size: str) -> None:
    wait_for_root("phase3-stage-judge-v1")
    if arm != "base" and size in ("31623", "max"):
        version = "v2" if arm == "pooled" else "v1"
        wait_for_root(f"phase3-eos-export-{model_id(arm, size)}-{version}")
    elif arm != "base":
        export_suffix = "v1" if size == "1000" else "cpu-v1"
        wait_for_root(f"phase3-export-{model_id(arm, size)}-{export_suffix}")


def candidate(arm: str, size: str = "1000") -> ModelConfig:
    base = load_model_config(LANE / "model-n0.yaml")
    if arm != "base":
        path = StoragePath(ROOT) / f"exports/{arm}/n{size}/hf"
        manifest = json.loads((path / "export-manifest.json").read_text())
        base = replace(base, location=str(path), identity=manifest["export_id"])
    return replace(
        base,
        name=f"sftscale134-phase3-{model_id(arm, size)}",
        resource_hint=replace(base.resource_hint, disk="240GB"),
        serve=replace(
            base.serve,
            max_model_len=CONTEXT,
            object_store_load_mode=ObjectStoreLoadMode.STAGE_LOCAL,
            vllm_extra_args=("--enable-expert-parallel",),
        ),
    )


def judge() -> ModelConfig:
    base = load_model_config(Path("experiments/evaluation/serve/models/Qwen/Qwen3.8-27B.yaml"))
    return replace(
        base,
        name="sftscale134-phase3-qwen-fp8",
        location=JUDGE_ROOT,
        identity=f"{JUDGE_REPO}@{JUDGE_REVISION}",
        revision=None,
        tokenizer=JUDGE_REPO,
        tokenizer_revision=JUDGE_REVISION,
        resource_hint=replace(base.resource_hint, gpu={"H100": 1}, cpu=16, memory="192GB", disk="120GB"),
        serve=replace(
            base.serve,
            tensor_parallel_size=1,
            max_model_len=CONTEXT,
            max_num_seqs=128,
            object_store_load_mode=ObjectStoreLoadMode.STAGE_LOCAL,
            vllm_extra_args=(*base.serve.vllm_extra_args, "--kv-cache-dtype", "fp8_e4m3"),
        ),
    )


def serving(model: ModelConfig, gpus: str) -> AbstractContextManager[RemoteInferenceSession]:
    accelerator = MARIN_EVAL_HARDWARE.select(model, Platform.GPU, gpus)
    return remote_inference(
        inference_config_for_model(
            model,
            replace(accelerator, target_cluster="cw-rno2a"),
            env_vars={key: os.environ[key] for key in ("HF_TOKEN",) if key in os.environ},
            priority=priority_band_value("batch"),
        )
    )


@contextmanager
def serving_candidate(arm: str, size: str, probe: StoragePath | None) -> Iterator[OpenAIEndpoint]:
    model = candidate(arm, size)
    check_eos_metadata(model)
    with serving(model, "H100x8") as solver:
        if probe is not None:
            verify_eos(model, probe, solver)
        yield _local_endpoint_session(solver).model.endpoint


def phase3_eval_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("arm", choices=("base", *DOSES))
    parser.add_argument("--size", default="1000")
    parser.add_argument("--eos-repaired", action="store_true")
    args = parser.parse_args()
    args.size = args.size.removeprefix("n")
    if args.arm == "base":
        if args.eos_repaired or args.size != "1000":
            parser.error("Use the existing Phase 3 base run")
    elif args.size not in DOSES[args.arm]:
        parser.error(f"Unknown dose: {args.arm}/{args.size}")
    return args


class CandidateClient:
    """Transport adapter for the author's existing finish-budget generator."""

    def __init__(self, client: httpx.AsyncClient, endpoint: OpenAIEndpoint):
        self.client = client
        self.endpoint = endpoint

    async def prompt_tokens(self, _key: str, messages: list[dict]) -> int:
        address = self.endpoint.base_url.rstrip("/").removesuffix("/v1")
        response = await self.client.post(
            f"{address}/tokenize",
            headers={"Authorization": f"Bearer {self.endpoint.api_key or 'EMPTY'}"},
            json={
                "model": self.endpoint.model,
                "messages": messages,
                "chat_template_kwargs": {"enable_thinking": True},
                "add_generation_prompt": True,
            },
        )
        response.raise_for_status()
        return response.json()["count"]

    async def chat(self, _key: str, messages: list[dict], limit: int) -> dict:
        wire = [
            {**message, "reasoning": message["reasoning_content"]} if message.get("reasoning_content") else message
            for message in messages
        ]
        return await chat(
            self.client,
            self.endpoint,
            wire,
            {"temperature": 1.0, "top_p": 0.95, "max_tokens": limit, "chat_template_kwargs": {"enable_thinking": True}},
        )


async def chat(client: httpx.AsyncClient, endpoint: OpenAIEndpoint, messages: list[dict], body: dict) -> dict:
    response = await client.post(
        f"{endpoint.base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {endpoint.api_key or 'EMPTY'}"},
        json={**body, "model": endpoint.model, "messages": messages, "stream": False},
    )
    response.raise_for_status()
    return response.json()


def prepare_response_budget(checkout: Path, directory: Path) -> None:
    """Bind the author's budget code to the pinned template and tokenizers."""
    student = directory / "snowball-tokenizer.json"
    student.write_bytes((StoragePath(INPUTS) / "tokenizer/tokenizer.json").read_bytes())
    tokenizer = directory / "super-tokenizer.json"
    tokenizer.write_bytes(source_bytes(f"https://huggingface.co/{SUPER_REPO}/resolve/{SUPER_REVISION}/tokenizer.json"))
    response_budget = importlib.import_module("tb_agents.response_budget")
    response_budget.TEMPLATE = str(checkout / "sft_snowball/snowball_chat_template.jinja")
    response_budget.TOKENIZER = str(student)
    response_budget.SUPER_TOKENIZER = str(tokenizer)
    example = {"role": "assistant", "reasoning_content": "One plus one", "content": "2"}
    response_budget.super_clip(example, 128)
    response_budget.super_clip(example, 1)


async def evaluate(root: StoragePath, solver: OpenAIEndpoint, grader: OpenAIEndpoint) -> None:
    arms = importlib.import_module("aa_evals.judges.arms").ARMS
    gen_flat = importlib.import_module("m5.ds.gen_flat")
    eval_gen = importlib.import_module("m5.imobench.eval_gen")
    eval_grade = importlib.import_module("m5.imobench.eval_grade")
    pb_judge = importlib.import_module("m5.imobench.pb_judge")
    gen_flat.KW["reasoning_effort"] = eval_gen.PROFILES["marin"]["effort"]
    answer = [
        row
        for row in rows("answerbench", ANSWERBENCH_SHA256)
        if row["Category"] in {"Algebra", "Combinatorics", "Geometry", "Number theory"}
    ]
    proof = rows("proofbench", PROOFBENCH_SHA256)
    if (len(answer), len(proof)) != (399, 60):
        raise ValueError("IMO corpus counts differ from the pinned releases")
    plan = [
        *[("imo_answer", row, repeat) for repeat in range(1, 5) for row in answer],
        *[("imo_proof", row, repeat) for repeat in range(1, 9) for row in proof],
    ]
    judge_body = {key: value for key, value in arms[JUDGE_ARM].extra.items() if value is not None}
    slots = asyncio.Semaphore(CONCURRENCY)
    async with httpx.AsyncClient(timeout=7200, limits=httpx.Limits(max_connections=CONCURRENCY)) as http:
        candidate_client = CandidateClient(http, solver)

        async def grade(prompt: str, parse: Callable[[str | None], bool | int | None]) -> float | None:
            for _ in range(3):
                reply = await chat(http, grader, [{"role": "user", "content": prompt}], judge_body)
                outcome = parse(reply["choices"][0]["message"].get("content"))
                if outcome is not None:
                    return float(outcome)
            return None

        async def attempt(suite: str, row: dict, repeat: int) -> tuple[str, float | None]:
            async with slots:
                problem_id = row["Problem ID"]
                key = hashlib.sha256(f"{suite}/{problem_id}/{repeat}".encode()).hexdigest()
                result = conditional_object(str(root / f"trials/{key}.json"))
                if prior := await asyncio.to_thread(result.read):
                    return suite, json.loads(prior.data)["score"]
                item = {
                    "id": key,
                    "rid": problem_id,
                    "group": problem_id,
                    "trace": repeat,
                    "messages": [{"role": "user", "content": row["Problem"]}],
                }
                generation = {}
                try:
                    generation = await gen_flat.generate(candidate_client, item, suite)
                    final = gen_flat.final_content(generation) or ""
                    if not final.strip():
                        score = 0.0
                    elif suite == "imo_answer":
                        score = await grade(
                            eval_grade.prompt(row["Problem"], final, row["Short Answer"]), eval_grade.verdict
                        )
                    else:
                        prompt = pb_judge.prompt(
                            {
                                "problem": row["Problem"],
                                "solution": row["Solution"],
                                "guidelines": row["Grading guidelines"],
                                "candidate": final,
                            }
                        )
                        points = await grade(prompt, pb_judge.parse_points)
                        score = None if points is None else points / 7
                except httpx.HTTPStatusError as exc:
                    message = exc.response.text.lower()
                    if (
                        not generation
                        and exc.response.status_code == 400
                        and "context" in message
                        and "maximum" in message
                    ):
                        generation, score = {"error": "ContextLengthExceededError"}, 0.0
                    else:
                        print(f"HTTP {exc.response.status_code} on {suite}/{problem_id}/{repeat}", flush=True)
                        return suite, None
                except httpx.TransportError as exc:
                    print(f"{type(exc).__name__} on {suite}/{problem_id}/{repeat}", flush=True)
                    return suite, None
                if score is not None:
                    payload = {**generation, "problem_id": problem_id, "suite": suite, "repeat": repeat, "score": score}
                    await asyncio.to_thread(result.write, json.dumps(payload).encode(), expected_version=None)
                return suite, score

        outcomes = await asyncio.gather(*(attempt(*trial) for trial in plan))
    report = {}
    for suite in ("imo_answer", "imo_proof"):
        assigned = [score for name, score in outcomes if name == suite]
        scored = [score for score in assigned if score is not None]
        report[suite] = {
            "assigned": len(assigned),
            "scored": len(scored),
            "mean": sum(scored) / len(scored) if scored else None,
        }
    print(json.dumps(report), flush=True)
    if any(value["scored"] * 10 < value["assigned"] * 9 for value in report.values()):
        raise ValueError("IMO results remain below scored coverage")
    conditional_object(str(root / "seal.json")).write(
        json.dumps({"author_revision": AUTHOR, "judge": JUDGE_REVISION, "benchmarks": report}).encode(),
        expected_version=None,
    )


def main() -> None:
    args = phase3_eval_args(__doc__)
    configure_coreweave_s3()
    wait_for_inputs(args.arm, args.size)
    cohort = args.arm if args.size == "1000" else model_id(args.arm, args.size)
    records = "evals-eos-v1" if args.eos_repaired else "evals-v1"
    root = StoragePath(ROOT) / f"{records}/imo/{cohort}"
    probe = root / "probe.json" if args.eos_repaired else None
    with TemporaryDirectory(prefix="sftscale134-imo-") as temp, author_checkout(Path(temp)) as checkout:
        prepare_response_budget(checkout, Path(temp))
        with serving_candidate(args.arm, args.size, probe) as solver, serving(judge(), "H100x1") as grader:
            asyncio.run(evaluate(root, solver, _local_endpoint_session(grader).model.endpoint))


if __name__ == "__main__":
    main()
