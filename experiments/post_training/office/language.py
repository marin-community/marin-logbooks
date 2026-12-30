# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Have GLM compose complete requests and blind-read them against the entire action catalog."""

import argparse
import asyncio
import json
import logging
import re
from collections import Counter
from hashlib import sha256

from marin.inference.config import ServedModelConfig, VllmEngineConfig, VllmLauncherType, VllmSource
from marin.inference.serve import local_inference
from openai import AsyncOpenAI
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.harness.office.contracts import Add, Input
from rolloutengine.harness.office.registry import OPERATIONS, SUITES

from .plans import Plan, plans

MODEL = "zai-org/GLM-4.7-Flash"
REVISION = "7dd20894a642a0aa287e9827cb1a1f7f91386b67"
BATCH = 192
WRITE = (
    "Write just the actual message a busy colleague would send to operations. Use ordinary English and short "
    "sentences. Use the exact full person and organization/event names. Make this ONE practical request. "
    "Weave in the relevant context naturally. Specify all listed changes and only those changes, including "
    "who gets what. Use roles or supplied names for staff. Identify each affected object plainly. No "
    "boilerplate, labels, step numbers, software terminology, invented facts, greetings, signoff, or "
    "instructions to keep other records unchanged. Never use identifiers like field names or action codes. "
    "Don't mention changes you aren't asking for. Output the message alone."
)
READ = (
    "You are interpreting an incoming work request. Select the actions explicitly requested from the numbered "
    "catalog below. Check the object, role and details. Include all requested actions even when two apply to "
    "one object. Do not infer extra changes. Reject ambiguous references, inconsistent requests, and requests "
    "containing changes outside this catalog by returning 0. Otherwise return ONLY the action numbers "
    "separated by commas, no explanation."
)
CONTEXT = {
    "travel": "traveler and event",
    "orders": "shopper and store",
    "clients": "client and account",
    "procurement": "vendor representative and supplier",
    "onboarding": "employee and team",
}
STYLES = ("quick internal chat", "concise email", "handoff note to a coworker", "direct request to an assistant")


def description(name: str) -> str:
    app, op = OPERATIONS[name]
    details = []
    for field, change in op.changes.items():
        if isinstance(change, Add):
            change = change.value
        if isinstance(change, Input):
            details.append(f"{field} from {change.field}")
        elif isinstance(change, (int, str)) and change:
            details.append(f"{field}={change}")
    return (f"{app}: {name} ({', '.join(details)})" if details else f"{app}: {name}").replace("_", " ")


def catalog(suite: str) -> list[str]:
    return sorted(op.name for ops in SUITES[suite].APPS.values() for op in ops)


def brief(plan: Plan, attempt: int) -> str:
    state, key = plan.fixture()
    case = state.cases[key]
    context = {
        "orders": ("warehouse", "product"),
        "travel": ("hotel", "city"),
        "clients": ("calendar", "title"),
        "procurement": ("requisitions", "item"),
        "onboarding": ("directory", "role"),
    }
    app, field = context[plan.suite]
    item = state.records[case.links[app]][field]
    style = STYLES[(int(plan.key[-2:], 16) + attempt) % len(STYLES)]
    changes = "\n".join(description(step) for step in plan.steps)
    return f"{style}. {CONTEXT[plan.suite]}: {case.contact} / {case.subject}. Context: {item}.\nChanges:\n{changes}"


def review(suite: str, message: str) -> str:
    options = "\n".join(f"{i}. {description(action)}" for i, action in enumerate(catalog(suite), 1))
    return f"{options}\n\nIncoming message:\n{message}"


def verdict(plan: Plan, row: dict) -> str:
    state, key = plan.fixture()
    case = state.cases[key]
    message = row["message"]
    if case.contact not in message or case.subject not in message:
        return "identity"
    if not 48 <= len(message) <= 880 or re.search(r"[_<>]|\b(first|second) service\b|\b[0-9]+[.)] ", message, re.I):
        return "format"
    if not re.fullmatch(r"\d+(?:\s*,\s*\d+)*", row["read"]):
        return "unclear"
    options = catalog(plan.suite)
    decoded = sorted(int(s) for s in row["read"].split(","))
    expected = sorted(options.index(s) + 1 for s in plan.steps)
    return "pass" if decoded == expected else "disagreement"


async def complete(client: AsyncOpenAI, model: str, instruction: str, data: str, temperature: float, limit: int) -> str:
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": instruction}, {"role": "user", "content": data}],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        temperature=temperature,
        max_tokens=limit,
    )
    choice = response.choices[0]
    return (choice.message.content or "").strip() if choice.finish_reason == "stop" else ""


async def compose(client: AsyncOpenAI, model: str, plan: Plan, attempt: int) -> dict:
    facts = brief(plan, attempt)
    message = await complete(client, model, WRITE, facts, 0.65 + attempt * 0.08, 200)
    read = await complete(client, model, READ, review(plan.suite, message), 0, 40) if message else ""
    row = dict(
        key=plan.key,
        model=MODEL,
        revision=REVISION,
        attempt=attempt,
        facts=sha256(facts.encode()).hexdigest(),
        message=message,
        read=read,
    )
    row["verdict"] = verdict(plan, row)
    return row


async def generate(output: StoragePath, base_url: str, model: str, population: list[Plan], attempt: int):
    counts = Counter()
    async with AsyncOpenAI(base_url=base_url, api_key="local", max_retries=2, timeout=360) as client:
        for start in [0, *range(24, len(population), BATCH)]:
            batch = population[start : start + (24 if start == 0 else BATCH)]
            path = output / f"part-{start:05}.jsonl"
            if path.exists():
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                if [r["key"] for r in rows] != [p.key for p in batch]:
                    raise ValueError("Different population at output path")
            else:
                rows = await asyncio.gather(*(compose(client, model, p, attempt) for p in batch))
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            counts.update(row["verdict"] for row in rows)
            print(f"Processed {counts.total()} / {len(population)}: {counts}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=StoragePath, required=True)
    parser.add_argument("--weights", default=MODEL)
    parser.add_argument("--retry", type=StoragePath)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    population = plans()
    if args.retry:
        keys = set(args.retry.read_text().splitlines())
        population = [p for p in population if p.key in keys]
    config = ServedModelConfig(
        weights=args.weights,
        revision=REVISION if args.weights == MODEL else None,
        api_model="office-glm",
        tensor_parallel_size=2,
        max_model_len=4096,
    )
    engine = VllmEngineConfig(
        launcher=VllmLauncherType.CUDA,
        source=VllmSource.MARIN_FORK,
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        extra_args=("--enable-prefix-caching", "--generation-config", "vllm"),
    )
    with local_inference(config, engine, num_chips=2) as session:
        endpoint = session.model.endpoint
        asyncio.run(generate(args.output, endpoint.base_url, endpoint.model, population, int(bool(args.retry))))


if __name__ == "__main__":
    main()
