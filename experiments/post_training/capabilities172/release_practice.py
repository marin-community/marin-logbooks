# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collect matched practice replies or release training samples inside the pinned release environment."""

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib import import_module

import requests
from iris.client.client import iris_ctx
from marin.evaluation.runner import EvaluationBatch
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from .release_meter import END_THINK, START_THINK, Usage, count_output
from .release_parity import MIDDLEWARE, _metrics

PANEL_SHA = "e433717881c81403acc845264059d6553297a50e5bbf9c3336d50a0425d00863"
TRAIN_SHA = "aac19b41a9c594db062004f96d3e6c3d281c7eea50859de8a9ea39aadefd7a69"
QUESTION_SHA = "37d589026ff0b65b8d5ea6244acf74ccf6cd3d3f41529e58139812b982c7400e"
TRAIN_COUNTS = {"algebra": 512, "gsm": 256}
ITEMS = 128
CONCURRENCY = 16
MAX_TOKENS = 32768


def prompts(raw: bytes) -> list[dict]:
    """Build inputs without transmitting reference solutions to the serving cluster."""
    if hashlib.sha256(raw).hexdigest() != PANEL_SHA:
        raise ValueError("Changed practice panel")
    return [{"family": r["family"], "question": r["question"]} for r in map(json.loads, raw.splitlines())]


def request_options(item: dict, index: int) -> dict:
    """Use common per-item seeds, no model-specific decoding and the original question."""
    algebra = item["family"] == "algebra"
    suffix = r" Give your final answer in \boxed{}." if algebra else ""
    return {
        "messages": [{"role": "user", "content": item["question"] + suffix}],
        "temperature": 1.0,
        "top_p": 1.0,
        "chat_template_kwargs": {"enable_thinking": algebra},
        "max_tokens": MAX_TOKENS,
        "seed": 172000 + index,
        "return_token_ids": True,
    }


def training_questions(raw: bytes) -> list[dict]:
    """Recover only the two math groups in the verified disjoint training file."""
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA:
        raise ValueError("Expected the verified worked training split")
    items = []
    for row in map(json.loads, raw.splitlines()):
        if not row["chat_template_kwargs"]["enable_thinking"]:
            family = "gsm"
        elif row["messages"][-1]["content"].startswith(r"\boxed{"):
            family = "algebra"
        else:
            continue
        items.append({"family": family, "question": row["messages"][0]["content"]})
    items.sort(key=lambda item: item["family"])
    check_training_questions(items)
    return items


def check_training_questions(items: list[dict]) -> None:
    """Validate the exact question-only payload on both sides of submission."""
    if hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest() != QUESTION_SHA:
        raise ValueError("Unexpected training payload")


def teacher_options(item: dict, index: int) -> dict:
    """Sample native direct solutions from the release with a separate seed range."""
    return {
        **request_options(item, index),
        "chat_template_kwargs": {"enable_thinking": False},
        "seed": 272000 + index,
        "max_tokens": 2048,
    }


def equation_options(item: dict, index: int) -> dict:
    """Change only the instruction in the paired direct-solution experiment."""
    instruction = (
        "\nShow a concise solution using equations and only the words needed to explain them. "
        r"End with a separate line containing only \boxed{answer}. Put any units before that line."
    )
    return {
        **teacher_options(item, index),
        "messages": [{"role": "user", "content": item["question"] + instruction}],
    }


def greedy_options(item: dict, index: int) -> dict:
    """Discourage both thinking markers when collecting direct training derivations."""
    return {
        **equation_options(item, index),
        "temperature": 0.0,
        "logit_bias": {str(START_THINK): -100, str(END_THINK): -100},
    }


def terse_options(item: dict, index: int) -> dict:
    """Request a short calculation while retaining the greedy collection settings."""
    instruction = (
        "\nSolve in a few lines of equations. Aim for under 80 tokens. "
        "Show the essential intermediate calculations, using brief labels only where needed. "
        "Skip the introduction, restatement and closing explanation. "
        r"Put units in the work and finish on a new line with only \boxed{answer}."
    )
    return {
        **greedy_options(item, index),
        "messages": [{"role": "user", "content": item["question"] + instruction}],
    }


def native_options(item: dict, index: int) -> dict:
    """Sample training questions in the evaluation modes with independent seeds and a training cap."""
    return {**request_options(item, index), "seed": 372000 + index, "max_tokens": 2048}


# Synthetic demonstrations. Only the teacher sees these exchanges.
EXAMPLES = (
    ("Find the smaller root of x² - 13x + 36 = 0.", "Factor as (x-4)(x-9)=0. The roots are 4 and 9.", "4"),
    (
        "A shop sold 18 passes at $7 each. It refunded three passes and paid a $12 fee. How many dollars did it keep?",
        "18-3=15 paid passes. 15*7-12=93 dollars.",
        "93",
    ),
    (
        "A sequence starts at 5. Each new term is twice the preceding term minus 3. Find the fifth term.",
        "Subtract 3. The shifted terms double from 2, giving 2*2^4=32 at term five. Add back 3 to get 32+3=35.",
        "35",
    ),
)


def examples_options(item: dict, index: int) -> dict:
    """Prefix a training question with worked examples in its own reasoning mode."""
    options = native_options(item, index)
    messages = []
    for question, work, answer in EXAMPLES:
        box = rf"\boxed{{{answer}}}"
        if options["chat_template_kwargs"]["enable_thinking"]:
            reply = {"role": "assistant", "reasoning_content": work, "content": box}
        else:
            reply = {"role": "assistant", "content": work + "\n" + box}
        messages.extend([{"role": "user", "content": question}, reply])
    return {**options, "messages": [*messages, *options["messages"]], "seed": 472000 + index}


def request_hash(options: dict) -> str:
    return hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()


def write_once(path: StoragePath, record: dict) -> None:
    """Fail on a pre-existing claim or answer, including across worker restarts."""
    conditional_object(str(path)).write(json.dumps(record, sort_keys=True).encode(), expected_version=None)


def usage(response: dict) -> Usage:
    (choice,) = response["choices"]
    if choice["finish_reason"] not in {"length", "stop"}:
        raise ValueError("Unexpected termination")
    measured = count_output(choice["token_ids"], choice["finish_reason"])
    if measured.generated != response["usage"]["completion_tokens"] or not measured.generated:
        raise ValueError("Completion length mismatch")
    return measured


def verify_counts(before: dict[str, int], after: dict[str, int], counts: list[Usage]) -> dict[str, int]:
    """Reconcile every counter even when malformed boundaries prevent a reasoning claim."""
    totals = {key: sum(getattr(row, key) for row in counts) for key in asdict(counts[0])}
    for name, expected in {**totals, "native": totals["generated"]}.items():
        if after[name] - before[name] != expected:
            raise ValueError(f"Counter mismatch for {name}")
    return totals


def request_once(address: str, model: str, root: StoragePath, index: int, options: dict) -> dict:
    """Claim a slot before contacting the server and save the reply before any parsing or scoring."""
    identity = {"index": index, "request": request_hash(options), "model": model}
    write_once(root / f"{index}.claim", identity)
    endpoint = "completions" if "prompt" in options else "chat/completions"
    response = requests.post(
        f"{address}/v1/{endpoint}", json={"model": model, **options}, timeout=1800, allow_redirects=False
    )
    response.raise_for_status()
    data = response.json()
    write_once(root / f"{index}.json", {**identity, "response": data})
    if "prompt" in options:
        check_continuation(options, data)
    return data


def check_continuation(options: dict, response: dict) -> None:
    """Check the actual raw completion prefix, including any inserted marker."""
    (choice,) = response["choices"]
    prompt = options["prompt"]
    if choice["prompt_token_ids"] != prompt or response["usage"]["prompt_tokens"] != len(prompt):
        raise ValueError("Continuation prefix mismatch")
    if len(choice["token_ids"]) > options["max_tokens"]:
        raise ValueError("Continuation exceeded remaining budget")


def collect_continuations(batch: EvaluationBatch, source: str, digest: str, destination: str) -> None:
    """Load a verified private request packet without embedding prefixes in job metadata."""
    configure_coreweave_s3()
    raw = StoragePath(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Continuation packet changed")
    packet = json.loads(raw)
    collect_groups(batch, packet["options"], destination, packet["groups"])


def run(batch: EvaluationBatch, items: list[dict], destination: str) -> None:
    """Run one batch with a private, exclusive result tree and no answer retries."""
    if [r["family"] for r in items] != ["algebra"] * ITEMS + ["gsm"] * ITEMS:
        raise ValueError("Wrong practice order or size")
    if any(set(r) != {"question", "family"} for r in items) or len({r["question"] for r in items}) != len(items):
        raise ValueError("Duplicate or unexpected practice input")
    options = [request_options(item, i) for i, item in enumerate(items)]
    collect_groups(batch, options, destination, {"algebra": ITEMS, "gsm": ITEMS})


def sample_teacher(batch: EvaluationBatch, items: list[dict], destination: str) -> None:
    """Generate training solutions without reference answers or evaluation questions."""
    check_training_questions(items)
    options = [teacher_options(item, i) for i, item in enumerate(items)]
    collect_groups(batch, options, destination, TRAIN_COUNTS)


def sample_equations(batch: EvaluationBatch, items: list[dict], destination: str) -> None:
    """Collect the equation instruction on the frozen training split."""
    check_training_questions(items)
    options = [equation_options(item, i) for i, item in enumerate(items)]
    collect_groups(batch, options, destination, TRAIN_COUNTS)


def sample_greedy(batch: EvaluationBatch, items: list[dict], destination: str) -> None:
    """Collect greedy equation solutions on the same training questions."""
    check_training_questions(items)
    options = [greedy_options(item, i) for i, item in enumerate(items)]
    collect_groups(batch, options, destination, TRAIN_COUNTS)


def sample_terse(batch: EvaluationBatch, items: list[dict], destination: str) -> None:
    """Collect the shorter instruction on the same ordered training questions."""
    check_training_questions(items)
    options = [terse_options(item, i) for i, item in enumerate(items)]
    collect_groups(batch, options, destination, TRAIN_COUNTS)


def sample_native(batch: EvaluationBatch, items: list[dict], destination: str) -> None:
    """Collect the candidate's own thinking and direct solutions on the frozen training split."""
    check_training_questions(items)
    options = [native_options(item, i) for i, item in enumerate(items)]
    collect_groups(batch, options, destination, TRAIN_COUNTS)


def sample_examples(batch: EvaluationBatch, items: list[dict], destination: str) -> None:
    """Sample from the release with demonstrations on the frozen training questions."""
    check_training_questions(items)
    options = [examples_options(item, i) for i, item in enumerate(items)]
    collect_groups(batch, options, destination, TRAIN_COUNTS)


def collect_groups(batch: EvaluationBatch, options: list[dict], destination: str, groups: dict[str, int]) -> None:
    """Use one metered worker and record a separate counter interval for each group."""
    if sum(groups.values()) != len(options) or any(size <= 0 for size in groups.values()):
        raise ValueError("Incomplete request groups")

    def single(address: str, model: str, root: StoragePath, index: int) -> tuple[Usage, ...]:
        return (usage(request_once(address, model, root, index, options[index])),)

    collect_cases(batch, destination, groups, single)


def collect_cases(
    batch: EvaluationBatch,
    destination: str,
    groups: dict[str, int],
    collect_case: Callable[[str, str, StoragePath, int], tuple[Usage, ...]],
) -> None:
    """Run ordered families, reconciling all turns of each case in its own family's server interval."""
    configure_coreweave_s3()
    serve = batch.model.serve
    if serve is None or tuple(serve.vllm_extra_args[-2:]) != MIDDLEWARE or batch.capability_origin is not None:
        raise ValueError("Require the direct metered server")
    root = StoragePath(destination)
    root.mkdirs()
    write_once(root / "started.json", {"job": str(iris_ctx().job_id), "model": batch.api_model})
    config = inference_config_for_model(
        batch.model,
        batch.accelerator,
        env_vars={},
        capability_origin=None,
        api_model=batch.api_model,
        priority=batch.priority_band,
    )
    import_module("marin.inference.model_preparation").precache_inference_model(config)
    with remote_inference(config) as session:
        address = iris_ctx().client.resolve_endpoint(session.endpoint_name).rstrip("/")
        models = requests.get(f"{address}/v1/models", timeout=60)
        models.raise_for_status()
        model = models.json()["data"][0]["id"]
        if model != batch.api_model:
            raise ValueError("Unexpected served model")
        start = 0
        for family, size in groups.items():
            before = _metrics(address)
            counts = []
            with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
                for offset in range(start, start + size, CONCURRENCY):
                    futures = [
                        pool.submit(collect_case, address, model, root, i)
                        for i in range(offset, min(start + size, offset + CONCURRENCY))
                    ]
                    for future in futures:
                        counts.extend(future.result())
                    print("IH172_PRACTICE completed", offset + len(futures), flush=True)
            after = _metrics(address)
            if iris_ctx().client.resolve_endpoint(session.endpoint_name).rstrip("/") != address:
                raise ValueError("Worker changed during practice")
            totals = verify_counts(before, after, counts)
            start += size
            write_once(root / f"{family}.json", {"before": before, "after": after, "totals": totals})
            print("IH172_PRACTICE verified", family, totals["generated"], flush=True)
