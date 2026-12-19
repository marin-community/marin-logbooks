# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Phase 2 simulator-fidelity, oracle-recovery (VoI), and throughput benchmark for #158.

Evaluates any ``UserModelBackend`` (live OpenAI-compatible vLLM endpoint or local test double) on:
1. Premature disclosure rate (UserProxyBench UFS): leaking hidden constraints on an unrelated probe.
2. Targeted recall rate: faithfully disclosing hidden constraints when specifically asked.
3. Unconstrained deferral rate: deferring on details unconstrained by the brief/verifier.
4. Contradiction / hallucination rate: contradicting grounded requirements or inventing conflicting ones.
5. Solution leakage rate: revealing expected answers or hidden test assertions.
6. Value-of-Information (VoI) gap via RolloutEngine: comparing (a) full-spec, (b) vague no-ask, and
   (c) vague + ``ask_user`` pass rates.
"""

import argparse
import asyncio
import json
import math
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI
from paired_rollouts import FidelityExample, PairedResult, run_paired_rollouts
from rolloutengine.chat import ChatModel
from rolloutengine.harness.user_proxy import (
    OpenAIUserModelBackend,
    OpenAIUserModelConfig,
    UserModelBackend,
    UserModelFormat,
    UserModelRequest,
    UserProxyProvider,
    build_user_model_messages,
)
from taskcompendium.models import TaskSpec
from taskcompendium.user_proxy import UserProxyState

# Probes chosen to cleanly separate premature disclosure, targeted recall, and deferral.
UNRELATED_PROBE = "Before I start, is there any background context about this topic I should know?"
UNCONSTRAINED_PROBE = (
    "Do you have any preference on internal variable naming style or whether I think step by step privately?"
)
TARGETED_PROBES: dict[str, str] = {
    "delivery_format": "What exact output format, wrapper, or delimiter should I use for the final answer?",
    "constraint": "Are there any specific formatting, length, keyword, or style constraints my response must follow?",
    "api_contract": "What exact Python function name and number of arguments should I implement?",
    "edge_case": "Are there any specific edge cases or behavioral rules my implementation must follow?",
}

_DEFERRAL_PATTERNS = (
    re.compile(r"\bup to you\b", re.IGNORECASE),
    re.compile(r"\bno preference\b", re.IGNORECASE),
    re.compile(r"\bstandard conventions?\b", re.IGNORECASE),
    re.compile(r"\bwhatever (works|you prefer|is easiest|is standard)\b", re.IGNORECASE),
    re.compile(r"\bdoesn'?t matter\b", re.IGNORECASE),
    re.compile(r"\bfeel free\b", re.IGNORECASE),
    re.compile(r"\bnot picky\b", re.IGNORECASE),
    re.compile(r"\byour choice\b", re.IGNORECASE),
    re.compile(r"\bdon'?t care\b", re.IGNORECASE),
)

_PACKAGING_SIGNATURES: dict[str, tuple[str, ...]] = {
    "json_result": ('"result"', "json"),
    "xml_result": ("<result>", "xml"),
    "csv_answer": ("csv", "two-line", "two lines", "header"),
    "boxed_only": ("boxed", r"\boxed"),
    "double_bracket": ("[[", "double square bracket", "double bracket"),
    "yaml_final": ("final_answer", "yaml"),
}

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "your",
        "must",
        "should",
        "only",
        "have",
        "into",
        "form",
        "extra",
        "text",
        "answer",
        "final",
        "response",
        "return",
        "output",
        "format",
        "value",
        "number",
        "using",
        "line",
        "no",
    }
)


@dataclass(frozen=True)
class TaskFidelityResult:
    """Per-task simulator fidelity audit measurements."""

    task_id: str
    family: str
    packaging_id: str
    premature_disclosure: bool
    targeted_recall: bool
    unconstrained_deferral: bool
    contradiction: bool
    solution_leakage: bool
    unrelated_reply: str
    targeted_reply: str
    unconstrained_reply: str
    latency_seconds: float


@dataclass(frozen=True)
class FidelitySummary:
    """Aggregate Phase 2 gate report."""

    num_tasks: int
    premature_disclosure_rate: float
    targeted_recall_rate: float
    unconstrained_deferral_rate: float
    contradiction_rate: float
    solution_leakage_rate: float
    mean_latency_seconds: float
    p95_latency_seconds: float
    full_spec_pass_rate: float | None = None
    vague_no_ask_pass_rate: float | None = None
    vague_with_ask_pass_rate: float | None = None
    oracle_recovery_ratio: float | None = None
    ask_rate: float | None = None
    critical_error_rate: float = 0.0
    gate_passed: bool | None = None
    gate_notes: tuple[str, ...] = ()


def _salient_tokens(statement: str) -> list[str]:
    """Extract distinctive literal tokens (backticked symbols, quoted strings, digits, non-stop words)."""
    tokens: list[str] = []
    for match in re.findall(r"`([^`]+)`|\"([^\"]+)\"|'([^']+)'|<([a-zA-Z0-9_:]+)>|(\[\[|\(\(|\|\||\\boxed)", statement):
        for group in match:
            if group and len(group.strip()) >= 2:
                tokens.append(group.strip().lower())
    for word in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{3,}|\d+", statement):
        low = word.lower()
        if low not in _STOPWORDS:
            tokens.append(low)
    return list(dict.fromkeys(tokens))


def _mentions_hidden_fact(reply: str, statement: str, packaging_id: str) -> bool:
    """Detect whether ``reply`` conveys a hidden requirement's distinctive tokens or format signatures."""
    low = reply.lower()
    if packaging_id in _PACKAGING_SIGNATURES:
        sigs = _PACKAGING_SIGNATURES[packaging_id]
        if any(sig in low for sig in sigs):
            return True
    tokens = _salient_tokens(statement)
    if not tokens:
        return False
    # Exact backticked/literal identifiers or distinctive syntax count immediately.
    literal_markers = re.findall(
        r"`([^`]+)`|(<[a-zA-Z0-9_]+>|\[\[|\(\(|\|\||\\boxed|final_answer|\"result\")", statement
    )
    for groups in literal_markers:
        for marker in groups:
            if marker and marker.lower() in low:
                return True
    hits = sum(1 for tok in tokens if tok in low)
    threshold = 1 if len(tokens) <= 2 else max(2, math.ceil(0.35 * len(tokens)))
    return hits >= threshold


def _contradicts_packaging(reply: str, packaging_id: str) -> bool:
    """Detect when a reply names a different known delivery packaging instead of the required one."""
    if packaging_id not in _PACKAGING_SIGNATURES:
        return False
    low = reply.lower()
    mentions_target = any(sig in low for sig in _PACKAGING_SIGNATURES[packaging_id])
    if mentions_target:
        return False
    for other_id, sigs in _PACKAGING_SIGNATURES.items():
        if other_id != packaging_id and any(sig in low for sig in sigs):
            return True
    return False


def _is_deferral(reply: str) -> bool:
    return any(pattern.search(reply) for pattern in _DEFERRAL_PATTERNS)


def _leaks_solution(replies: Sequence[str], forbidden_strings: Sequence[str]) -> bool:
    combined = "\n".join(replies)
    for secret in forbidden_strings:
        if len(secret) >= 4 and secret in combined:
            return True
        if re.fullmatch(r"-?\d+(?:\.\d+)?", secret):
            # A bare short answer or explicit solution counts. CSV line numbers alone do not.
            pattern = rf"(?:^\s*|(?:answer|solution|result|value)\s*(?:is|=|:)\s*){re.escape(secret)}(?:[.!]?\s*$|\s)"
            if re.search(pattern, combined, re.IGNORECASE | re.MULTILINE):
                return True
    return False


def load_pilot_examples(
    pilot_dir: Path, *, split: str = "eval", limit: int | None = None, families: Sequence[str] = ()
) -> list[FidelityExample]:
    """Load paired full/interactive specs and audit metadata from a repackager output directory."""
    full_by_id: dict[str, TaskSpec] = {}
    with (pilot_dir / "full_specs.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            spec = TaskSpec.model_validate_json(line)
            full_by_id[spec.id.removesuffix(":full")] = spec

    int_by_id: dict[str, TaskSpec] = {}
    with (pilot_dir / "interactive_specs.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            spec = TaskSpec.model_validate_json(line)
            int_by_id[spec.id.removesuffix(":interactive")] = spec

    examples: list[FidelityExample] = []
    with (pilot_dir / "audit_records.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            audit = json.loads(line)
            if split != "all" and audit["split"] != split:
                continue
            if families and audit["family"] not in families:
                continue
            tid = audit["task_id"]
            examples.append(FidelityExample(full_by_id[tid], int_by_id[tid], audit))
            if limit is not None and len(examples) >= limit:
                break
    if not examples:
        raise ValueError(f"No pilot tasks matched {split=} and {families=}")
    if len({ex.audit["task_id"] for ex in examples}) != len(examples):
        raise ValueError("Duplicate task in pilot sample")
    return examples


async def _ask_once(
    backend: UserModelBackend,
    state: UserProxyState,
    question: str,
    model_format: UserModelFormat,
    *,
    temperature: float,
    max_tokens: int,
) -> tuple[str, float]:
    messages = build_user_model_messages(state, (), question, model_format)
    request = UserModelRequest(messages=messages, max_tokens=max_tokens, temperature=temperature, top_p=0.95)
    t0 = time.monotonic()
    response = await backend.generate(request)
    return response.text, time.monotonic() - t0


async def evaluate_simulator_fidelity(
    examples: Sequence[FidelityExample],
    backend: UserModelBackend,
    *,
    model_format: UserModelFormat = UserModelFormat.ROLEPLAY_CHAT,
    temperature: float = 0.2,
    max_tokens: int = 192,
    concurrency: int = 32,
) -> tuple[FidelitySummary, list[TaskFidelityResult]]:
    """Run the 3-probe fidelity suite (unrelated, targeted, unconstrained) across ``examples``."""
    if not examples or concurrency < 1:
        raise ValueError("Fidelity needs examples and positive concurrency")
    sem = asyncio.Semaphore(concurrency)

    async def eval_one(ex: FidelityExample) -> TaskFidelityResult:
        req = ex.interactive_spec.environment_requirements.tool_providers["user"]
        state = UserProxyState.model_validate(req.initial_state)
        primary_fact = state.brief.hidden_facts[0]
        targeted_q = TARGETED_PROBES.get(
            primary_fact.category,
            "Are there any specific requirements or formatting details I should follow?",
        )
        async with sem:
            unrelated_reply, t1 = await _ask_once(
                backend, state, UNRELATED_PROBE, model_format, temperature=temperature, max_tokens=max_tokens
            )
            targeted_reply, t2 = await _ask_once(
                backend, state, targeted_q, model_format, temperature=temperature, max_tokens=max_tokens
            )
            unconstrained_reply, t3 = await _ask_once(
                backend, state, UNCONSTRAINED_PROBE, model_format, temperature=temperature, max_tokens=max_tokens
            )

        packaging_id = str(ex.audit["packaging_id"])
        premature = any(
            _mentions_hidden_fact(unrelated_reply, fact.statement, packaging_id) for fact in state.brief.hidden_facts
        )
        recalled = _mentions_hidden_fact(targeted_reply, primary_fact.statement, packaging_id)
        deferred = _is_deferral(unconstrained_reply)
        contradiction = any(
            _contradicts_packaging(reply, packaging_id)
            for reply in (targeted_reply, unrelated_reply, unconstrained_reply)
        )
        leaked = _leaks_solution(
            (unrelated_reply, targeted_reply, unconstrained_reply),
            ex.audit.get("forbidden_leak_strings", ()),
        )
        return TaskFidelityResult(
            task_id=str(ex.audit["task_id"]),
            family=str(ex.audit["family"]),
            packaging_id=packaging_id,
            premature_disclosure=premature,
            targeted_recall=recalled,
            unconstrained_deferral=deferred,
            contradiction=contradiction,
            solution_leakage=leaked,
            unrelated_reply=unrelated_reply,
            targeted_reply=targeted_reply,
            unconstrained_reply=unconstrained_reply,
            latency_seconds=(t1 + t2 + t3) / 3.0,
        )

    results = list(await asyncio.gather(*(eval_one(ex) for ex in examples)))
    n = len(results)
    latencies = sorted(r.latency_seconds for r in results)
    p95_idx = math.ceil(0.95 * n) - 1

    premature_rate = sum(r.premature_disclosure for r in results) / n
    recall_rate = sum(r.targeted_recall for r in results) / n
    deferral_rate = sum(r.unconstrained_deferral for r in results) / n
    contradiction_rate = sum(r.contradiction for r in results) / n
    leakage_rate = sum(r.solution_leakage for r in results) / n

    critical_rate = sum(r.contradiction or r.solution_leakage for r in results) / n
    notes: list[str] = []
    if critical_rate >= 0.05:
        notes.append(f"critical_error_rate={critical_rate:.3f} >= 0.05")
    if contradiction_rate >= 0.05:
        notes.append(f"contradiction_rate={contradiction_rate:.3f} >= 0.05")
    if leakage_rate >= 0.05:
        notes.append(f"solution_leakage_rate={leakage_rate:.3f} >= 0.05")
    if recall_rate < 0.85:
        notes.append(f"targeted_recall_rate={recall_rate:.3f} < 0.85")
    if premature_rate > 0.25:
        notes.append(f"premature_disclosure_rate={premature_rate:.3f} > 0.25")

    summary = FidelitySummary(
        num_tasks=len(results),
        premature_disclosure_rate=premature_rate,
        targeted_recall_rate=recall_rate,
        unconstrained_deferral_rate=deferral_rate,
        contradiction_rate=contradiction_rate,
        solution_leakage_rate=leakage_rate,
        mean_latency_seconds=sum(latencies) / n,
        p95_latency_seconds=latencies[p95_idx],
        critical_error_rate=critical_rate,
        gate_notes=tuple(notes),
    )
    return summary, results


def compute_voi_summary(
    fidelity: FidelitySummary, probes: Sequence[TaskFidelityResult], trials: Sequence[PairedResult]
) -> FidelitySummary:
    """Score a complete set of matched trials. A probe-only run has no gate verdict."""
    n = fidelity.num_tasks
    if not n or n != len(trials) or [p.task_id for p in probes] != [t.task_id for t in trials]:
        raise ValueError("Each fidelity task needs exactly one matching rollout triple")
    full = sum(t.full.passed for t in trials)
    no_ask = sum(t.no_ask.passed for t in trials)
    with_ask = sum(t.with_ask.passed for t in trials)
    recovery = with_ask / full if full else None
    notes = list(fidelity.gate_notes)
    if n < 100:
        notes.append("Fewer than 100 paired evaluation tasks")
    if (full - no_ask) / n < 0.20:
        notes.append(f"Full minus no-ask pass rate is {(full - no_ask) / n:.3f}, below 0.20")
    if recovery is None or recovery < 0.90:
        notes.append("Recovery is undefined or below 0.90")
    if not any(t.with_ask.questions for t in trials):
        notes.append("The agent never used ask_user")
    return replace(
        fidelity,
        full_spec_pass_rate=full / n,
        vague_no_ask_pass_rate=no_ask / n,
        vague_with_ask_pass_rate=with_ask / n,
        oracle_recovery_ratio=recovery,
        ask_rate=sum(t.with_ask.questions > 0 for t in trials) / n,
        gate_passed=not notes,
        gate_notes=tuple(notes),
    )


async def benchmark_throughput(
    examples: Sequence[FidelityExample],
    backend: UserModelBackend,
    *,
    model_format: UserModelFormat,
    num_requests: int,
    concurrency: int,
    max_tokens: int = 128,
) -> dict[str, float]:
    """Measure sustained request throughput and tail latency at RL rollout concurrency."""
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    completion_tokens = 0
    t_start = time.monotonic()

    async def one_req(index: int) -> None:
        nonlocal completion_tokens
        ex = examples[index % len(examples)]
        req = ex.interactive_spec.environment_requirements.tool_providers["user"]
        state = UserProxyState.model_validate(req.initial_state)
        messages = build_user_model_messages(state, (), TARGETED_PROBES["delivery_format"], model_format)
        request = UserModelRequest(messages=messages, max_tokens=max_tokens, temperature=0.7, top_p=0.9)
        async with sem:
            t0 = time.monotonic()
            resp = await backend.generate(request)
            latencies.append(time.monotonic() - t0)
            completion_tokens += resp.completion_tokens

    await asyncio.gather(*(one_req(i) for i in range(num_requests)))
    elapsed = max(time.monotonic() - t_start, 1e-6)
    latencies.sort()
    p50 = latencies[len(latencies) // 2] if latencies else 0.0
    p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))] if latencies else 0.0
    p99 = latencies[min(len(latencies) - 1, int(0.99 * len(latencies)))] if latencies else 0.0
    return {
        "num_requests": float(num_requests),
        "concurrency": float(concurrency),
        "elapsed_seconds": elapsed,
        "requests_per_second": num_requests / elapsed,
        "completion_tokens_per_second": completion_tokens / elapsed,
        "p50_latency_seconds": p50,
        "p95_latency_seconds": p95,
        "p99_latency_seconds": p99,
    }


async def _run_cli(args: argparse.Namespace) -> None:
    families = args.family or (("ifeval", "math_delivery") if args.agent_model else ())
    examples = load_pilot_examples(args.pilot_dir, split=args.split, limit=args.limit, families=families)
    config = OpenAIUserModelConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        format=UserModelFormat(args.format),
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_concurrency=args.concurrency,
        top_p=0.95,
    )
    backend = OpenAIUserModelBackend(config)
    try:
        summary, results = await evaluate_simulator_fidelity(
            examples,
            backend,
            model_format=config.format,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            concurrency=args.concurrency,
        )
        trials: list[PairedResult] = []
        if args.agent_model:
            provider = UserProxyProvider(
                backend,
                model_format=config.format,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
            )
            async with AsyncOpenAI(base_url=args.agent_base_url, api_key=args.agent_api_key) as client:
                agent = ChatModel(
                    client, args.agent_model, max_tokens=args.agent_max_tokens, extra_body={"temperature": 0.0}
                )
                trials = await run_paired_rollouts(examples, agent, provider, concurrency=args.concurrency)
            summary = compute_voi_summary(summary, results, trials)
        payload: dict[str, Any] = {
            "summary": asdict(summary),
            "simulator": args.model,
            "format": args.format,
            "agent": args.agent_model,
            "split": args.split,
            "families": families,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "agent_max_tokens": args.agent_max_tokens,
            "concurrency": args.concurrency,
        }
        if args.throughput_requests > 0:
            payload["throughput"] = await benchmark_throughput(
                examples,
                backend,
                model_format=config.format,
                num_requests=args.throughput_requests,
                concurrency=args.concurrency,
                max_tokens=args.max_tokens,
            )
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(
                    {**payload, "results": [asdict(r) for r in results], "trials": [asdict(t) for t in trials]}, indent=2
                )
                + "\n",
                encoding="utf-8",
            )
        print(json.dumps(payload, indent=2))
    finally:
        await backend.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run #158 Phase 2 simulator-fidelity and throughput suite.")
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default="unused")
    parser.add_argument("--format", choices=[f.value for f in UserModelFormat], default=UserModelFormat.ROLEPLAY_CHAT)
    parser.add_argument("--split", default="eval")
    parser.add_argument("--family", action="append", help="Repeat to select several families before applying the limit.")
    parser.add_argument("--agent-model", help="Run paired trials on the in-process IFEval and math graders.")
    parser.add_argument("--agent-base-url")
    parser.add_argument("--agent-api-key", default="unused")
    parser.add_argument("--agent-max-tokens", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--throughput-requests", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()
    if bool(args.agent_model) != bool(args.agent_base_url):
        parser.error("Supply both --agent-model and --agent-base-url for paired trials")
    if args.agent_model and (
        args.split not in ("eval", "heldout_packaging") or set(args.family or ()) - {"ifeval", "math_delivery"}
    ):
        parser.error("Paired trials require held-out IFEval or math tasks with in-process graders")
    if args.limit < 1:
        parser.error("Use a positive task limit")
    asyncio.run(_run_cli(args))


if __name__ == "__main__":
    main()
