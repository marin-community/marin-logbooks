# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Generate and save one-reply Lean 4 attempts (miniF2F + ProofNet-Verified, avg8) on H100x8.

Decouples GPU generation from Lean kernel-replay grading so H100s never sit idle waiting for
Lean compilation, and saved replies can be re-graded after grader updates (#12511) at zero GPU cost.
"""

import argparse
import asyncio
import json
import logging
import urllib.request
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from openai import AsyncOpenAI
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.models import ImportRejection

from experiments.evaluation.benchmarks.lean import (
    MINIF2F_COMPETITION,
    MINIF2F_TEST_URL,
    PROOFNET_LEFT_OUT,
    minif2f_contract,
    minif2f_rows,
)
from experiments.post_training.task_curation.datasets.lean.lean_grade import LEAN_VERSION
from experiments.post_training.task_curation.datasets.lean.proofs import (
    INSTRUCTIONS,
    PROOFNET_VERIFIED_REVISION,
    proofnet_contract,
)

DEFAULT_OUTPUT_PREFIX = "s3://marin-rno2a/marin/experiments/lean-snowball/replies"
TRIALS = 8
TEMPERATURE = 1.0
MAX_TOKENS = 32768
CONCURRENCY = 64


def load_minif2f_tasks(tmp: Path) -> list[dict]:
    """Load all 244 frozen miniF2F test tasks with exact main prompts and contracts."""
    test_lean = tmp / "Test.lean"
    test_lean.write_bytes(urllib.request.urlopen(MINIF2F_TEST_URL).read())
    tasks = []
    for idx, row in enumerate(minif2f_rows(StoragePath(str(test_lean)))):
        contract = minif2f_contract(row)
        if isinstance(contract, ImportRejection):
            raise RuntimeError(f"Unexpected miniF2F rejection on {row.get('name')}: {contract}")
        comp = MINIF2F_COMPETITION.match(contract.target)
        prompt = INSTRUCTIONS.format(
            version=LEAN_VERSION,
            informal=(row.get("informal") or "").strip(),
            prefix=contract.prefix,
            statement=contract.statement,
        )
        tasks.append(
            {
                "benchmark": "minif2f",
                "index": idx,
                "name": contract.target,
                "group": comp.group(1) if comp else "other",
                "prompt": prompt,
                "contract": asdict(contract),
            }
        )
    if len(tasks) != 244:
        raise RuntimeError(f"Expected 244 miniF2F tasks, got {len(tasks)}")
    return tasks


def load_proofnet_tasks() -> list[dict]:
    """Load all 365 frozen ProofNet-Verified tasks with exact main prompts and contracts."""
    path = hf_hub_download(
        repo_id="marcusm117/ProofNet-Verified",
        revision=PROOFNET_VERIFIED_REVISION,
        filename="proofnet-verified.jsonl",
        repo_type="dataset",
    )
    tasks = []
    with Path(path).open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("index") in PROOFNET_LEFT_OUT:
                continue
            contract = proofnet_contract(row)
            if isinstance(contract, ImportRejection):
                raise RuntimeError(f"Unexpected ProofNet rejection on {row.get('name')}: {contract}")
            prompt = INSTRUCTIONS.format(
                version=LEAN_VERSION,
                informal=row["informal_stmt"].strip(),
                prefix=contract.prefix,
                statement=contract.statement,
            )
            tasks.append(
                {
                    "benchmark": "proofnet-verified",
                    "index": row["index"],
                    "name": contract.target,
                    "group": row.get("textbook", "unknown"),
                    "prompt": prompt,
                    "contract": asdict(contract),
                }
            )
    if len(tasks) != 365:
        raise RuntimeError(f"Expected 365 ProofNet-Verified tasks, got {len(tasks)}")
    return tasks


async def generate_benchmark(
    client: AsyncOpenAI,
    served_model: str,
    tasks: list[dict],
    *,
    trials: int,
    max_tokens: int | None,
    concurrency: int,
) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)
    completed = 0
    total = len(tasks) * trials

    async def one(task: dict, trial: int) -> dict:
        nonlocal completed
        async with sem:
            last_error: str | None = None
            for attempt in range(5):
                try:
                    kwargs: dict = {
                        "model": served_model,
                        "messages": [{"role": "user", "content": task["prompt"]}],
                        "temperature": TEMPERATURE,
                        "seed": trial,
                        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
                    }
                    if max_tokens is not None and max_tokens > 0:
                        kwargs["max_tokens"] = max_tokens
                    resp = await client.chat.completions.create(**kwargs)
                    choice = resp.choices[0]
                    msg = choice.message
                    reasoning = getattr(msg, "reasoning_content", None) or (msg.model_extra or {}).get(
                        "reasoning_content"
                    )
                    usage = resp.usage
                    completed += 1
                    if completed % 100 == 0 or completed == total:
                        logging.info("[%s] %d/%d replies generated", task["benchmark"], completed, total)
                    return {
                        "benchmark": task["benchmark"],
                        "index": task["index"],
                        "name": task["name"],
                        "group": task["group"],
                        "trial": trial,
                        "contract": task["contract"],
                        "content": msg.content or "",
                        "reasoning_content": reasoning or "",
                        "finish_reason": choice.finish_reason,
                        "prompt_tokens": usage.prompt_tokens if usage else None,
                        "completion_tokens": usage.completion_tokens if usage else None,
                        "error": None,
                    }
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    await asyncio.sleep(min(30, 2**attempt))
            completed += 1
            logging.warning("[%s] %s trial %d failed: %s", task["benchmark"], task["name"], trial, last_error)
            return {
                "benchmark": task["benchmark"],
                "index": task["index"],
                "name": task["name"],
                "group": task["group"],
                "trial": trial,
                "contract": task["contract"],
                "content": "",
                "reasoning_content": "",
                "finish_reason": "error",
                "prompt_tokens": None,
                "completion_tokens": None,
                "error": last_error,
            }

    coros = [one(task, trial) for task in tasks for trial in range(trials)]
    return await asyncio.gather(*coros)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument(
        "--max-tokens", type=int, default=MAX_TOKENS, help="Max output tokens (0 = omit, use full max_model_len)."
    )
    parser.add_argument("--benchmarks", default="minif2f,proofnet_verified")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    args = parser.parse_args()

    configure_coreweave_s3()
    model = load_model_config(args.model_config)
    selected = tuple(b.strip() for b in args.benchmarks.split(",") if b.strip())
    bench_tasks: list[tuple[str, list[dict]]] = []
    if "minif2f" in selected:
        with TemporaryDirectory() as tmp:
            bench_tasks.append(("minif2f", load_minif2f_tasks(Path(tmp))))
    if "proofnet_verified" in selected:
        bench_tasks.append(("proofnet_verified", load_proofnet_tasks()))
    logging.info(
        "Loaded benchmarks %s (trials=%d, max_tokens=%s)",
        [(n, len(t)) for n, t in bench_tasks],
        args.trials,
        args.max_tokens,
    )

    accelerator = AcceleratorChoice(
        platform=Platform.GPU,
        tpu_type=None,
        gpu_type="H100",
        gpu_count=8,
        region=None,
        target_cluster="cw-rno2a",
        geometry=None,
    )
    serve_cfg = inference_config_for_model(
        model,
        accelerator,
        env_vars={},
        priority=priority_band_value("batch"),
        request_timeout_seconds=model.evaluation_request_timeout or 7200,
        secret_refs=("secret/tasks/users/me/evals",),
    )
    out_dir = StoragePath(args.output_prefix) / args.run_id
    with remote_inference(serve_cfg) as session:
        endpoint = session.model.endpoint
        client = AsyncOpenAI(
            base_url=endpoint.base_url,
            api_key=endpoint.api_key or "local-endpoint",
            timeout=model.evaluation_request_timeout or 7200,
        )
        for bench_name, tasks in bench_tasks:
            results = asyncio.run(
                generate_benchmark(
                    client,
                    endpoint.model,
                    tasks,
                    trials=args.trials,
                    max_tokens=args.max_tokens if args.max_tokens > 0 else None,
                    concurrency=args.concurrency,
                )
            )
            payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n"
            dest = out_dir / f"{bench_name}.jsonl"
            dest.write_text(payload, auto_mkdir=True)
            length_stops = sum(1 for r in results if r["finish_reason"] == "length")
            errors = sum(1 for r in results if r["error"] is not None)
            logging.info("Saved %s (%d rows, length_stops=%d, errors=%d)", dest, len(results), length_stops, errors)


if __name__ == "__main__":
    main()
