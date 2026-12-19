# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay a finite frozen AgentX cohort through an OpenAI completions endpoint."""

import argparse
import asyncio
import hashlib
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from graphlib import TopologicalSorter
from pathlib import Path

import httpx
from transformers import AutoTokenizer

CACHE_KEY = "61253815fe5f93bba304b7af5fe18edb"
MODEL = "open-athena/Marin-Snowball-67B-A2B-v0.1"
MODEL_REVISION = "adc0078a19a4383bc998fcdb43867b3360baf5f3"
MAX_CONTEXT = 65_536
TurnKey = tuple[str, int]


@dataclass(frozen=True)
class Turn:
    key: TurnKey
    root: str
    predecessors: tuple[TurnKey, ...]
    prompt: list[int]
    output_tokens: int
    request_id: str
    affinity: str


def read_dataset(bundle: Path) -> tuple[dict, str]:
    native = bundle / "native" / CACHE_KEY
    index_bytes = (native / "index.dat").read_bytes()
    index = json.loads(index_bytes)
    payload = (native / "dataset.dat").read_bytes()
    if index["format"] != "conversation" or index["total_size"] != len(payload):
        raise ValueError("Expected the uncompressed AgentX conversation mmap")
    conversations = {}
    for key in index["conversation_ids"]:
        entry = index["offsets"][key]
        offset, size = entry["offset"], entry["size"]
        conversations[key] = json.loads(payload[offset : offset + size])
    return conversations, hashlib.sha256(index_bytes + payload).hexdigest()


def load_graph(conversations: dict) -> tuple[dict[TurnKey, set[TurnKey]], dict[str, str]]:
    predecessors = {}
    roots = {}
    for name, conv in conversations.items():
        ancestor = name
        seen = set()
        while not conversations[ancestor]["is_root"]:
            if ancestor in seen:
                raise ValueError("Cyclic trace ancestry")
            seen.add(ancestor)
            ancestor = conversations[ancestor]["parent_conversation_id"]
        roots[name] = ancestor
        for index in range(len(conv["turns"])):
            predecessors[name, index] = {(name, index - 1)} if index else set()

    for name, conv in conversations.items():
        branches = {branch["branch_id"]: branch for branch in conv["branches"]}
        for index, turn in enumerate(conv["turns"]):
            for branch_id in turn["branch_ids"]:
                branch = branches[branch_id]
                if (branch["mode"], branch["dispatch_timing"]) != ("spawn", "post"):
                    raise ValueError("The frozen cohort requires post-turn spawn branches")
                for child in branch["child_conversation_ids"]:
                    predecessors[child, 0].add((name, index))
            for dependency in turn["prerequisites"]:
                if dependency["kind"] != "spawn_join":
                    raise ValueError("Unexpected dependency in the frozen cohort")
                child_ids = dependency["child_conversation_ids"]
                if child_ids is None:
                    child_ids = branches[dependency["branch_id"]]["child_conversation_ids"]
                for child in child_ids:
                    predecessors[name, index].add((child, len(conversations[child]["turns"]) - 1))

    if any(not predecessors[name, 0] for name in conversations if roots[name] != name):
        raise ValueError("The replay graph contains an orphan child")
    tuple(TopologicalSorter(predecessors).static_order())
    return predecessors, roots


def freeze_turns(bundle: Path, copies: int, namespace: str) -> tuple[list[Turn], dict]:
    conversations, source_digest = read_dataset(bundle)
    predecessors, roots = load_graph(conversations)
    tokenizer_path = (
        bundle / "hf" / "hub" / "models--open-athena--Marin-Snowball-67B-A2B-v0.1" / "snapshots" / MODEL_REVISION
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    end_of_turn = tokenizer.convert_tokens_to_ids("<|eot_id|>")

    def render(messages, affinity):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            custom_instructions=f"Replay lane {affinity}.",
            return_dict=False,
        )

    def lane_prefix(affinity):
        rendered = render([{"role": "user", "content": "Replay warmup."}], affinity)
        return rendered[: rendered.index(end_of_turn) + 1]

    template_lane = "0" * 16
    template_prefix = lane_prefix(template_lane)
    suffixes = {}
    for name, conv in conversations.items():
        if conv["context_mode"] != "deltas_with_responses":
            raise ValueError("Expected frozen response-aware deltas")
        if conv["system_message"] or conv["user_context_message"]:
            raise ValueError("Unexpected shared context in the frozen cohort")
        messages = []
        for index, turn in enumerate(conv["turns"]):
            if turn["reset_context"]:
                messages = []
            messages.extend(turn["raw_messages"])
            rendered = render(messages, template_lane)
            if rendered[: len(template_prefix)] != template_prefix:
                raise ValueError("Snowball template does not isolate the replay lane in the system prefix")
            suffixes[name, index] = (rendered[len(template_prefix) :], turn["max_tokens"])

    digest = hashlib.sha256()
    turns = []
    for copy in range(copies):
        affinities = {
            root: hashlib.sha256(f"{namespace}/{copy}/{root}".encode()).hexdigest()[:16] for root in set(roots.values())
        }
        prefixes = {root: lane_prefix(affinity) for root, affinity in affinities.items()}
        for (name, index), (suffix, output_tokens) in suffixes.items():
            root = roots[name]
            encoded = prefixes[root] + suffix
            if len(encoded) + output_tokens > MAX_CONTEXT:
                raise ValueError(f"Trace turn {index} exceeds {MAX_CONTEXT} tokens after adding its replay namespace")
            key = (f"{copy}/{name}", index)
            parents = tuple((f"{copy}/{parent}", step) for parent, step in sorted(predecessors[name, index]))
            request_id = hashlib.sha256(f"{namespace}/{key}".encode()).hexdigest()[:20]
            digest.update(json.dumps([request_id, parents, encoded, output_tokens], separators=(",", ":")).encode())
            turns.append(Turn(key, f"{copy}/{root}", parents, encoded, output_tokens, request_id, affinities[root]))
    return turns, {
        "cohort_sha256": digest.hexdigest(),
        "source_sha256": source_digest,
        "copies_per_trace": copies,
        "root_traces": len(set(roots.values())) * copies,
        "turns": len(turns),
        "input_tokens": sum(len(turn.prompt) for turn in turns),
        "output_tokens": sum(turn.output_tokens for turn in turns),
        "max_input_tokens": max(len(turn.prompt) for turn in turns),
    }


class TraceRouting(StrEnum):
    HASH = "hash"
    STRIPED = "striped"

    def replica(self, turn: Turn, replicas: int) -> int:
        if self is TraceRouting.STRIPED:
            # The copies carry the same root traces. Stripe the copies to balance workload
            # composition while keeping each trace tree on a single replica.
            return int(turn.root.split("/", 1)[0]) % replicas
        return int(turn.affinity, 16) % replicas


class TracePriority(StrEnum):
    FIFO = "fifo"
    CRITICAL_PATH = "critical-path"


def critical_path_budgets(turns: list[Turn]) -> dict[str, int]:
    """Sum the declared output budgets along the longest dependency path per trace."""
    by_key = {turn.key: turn for turn in turns}
    graph = TopologicalSorter({turn.key: turn.predecessors for turn in turns})
    path_cost = {}
    trace_cost = defaultdict(int)
    for key in graph.static_order():
        turn = by_key[key]
        path_cost[key] = turn.output_tokens + max((path_cost[parent] for parent in turn.predecessors), default=0)
        trace_cost[turn.root] = max(trace_cost[turn.root], path_cost[key])
    return dict(trace_cost)


def ordered_turns(turns: list[Turn], hints: Path | None) -> tuple[list[Turn], str | None]:
    """Order roots by their prior service times, retaining copy order within each family."""
    if hints is None:
        return turns, None
    payload = hints.read_bytes()
    costs = json.loads(payload)
    families = {turn.root.split("/", 1)[1] for turn in turns}
    if not isinstance(costs, dict) or any(
        type(costs.get(family)) not in (int, float) or not math.isfinite(costs[family]) or costs[family] <= 0
        for family in families
    ):
        raise ValueError("Expected a positive finite cost for each task family")
    ordered = sorted(turns, key=lambda turn: costs[turn.root.split("/", 1)[1]], reverse=True)
    return ordered, hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class Ingress:
    """A trace window owns either one native worker or contiguous vLLM data-parallel ranks."""

    url: str
    first_rank: int = 0
    rank_count: int = 0

    def target_rank(self, ordinal: int) -> int | None:
        return self.first_rank + ordinal % self.rank_count if self.rank_count else None


def vllm_ingresses(urls: list[str], dp_size: int, windows: int) -> list[Ingress]:
    """Split each vLLM endpoint into equally sized admission windows with stable rank affinity."""
    if not urls or windows < 1 or windows % len(urls):
        raise ValueError("Distribute the trace windows evenly over the supplied vLLM endpoints")
    per_endpoint = windows // len(urls)
    if dp_size < 1 or dp_size % per_endpoint:
        raise ValueError("Each admission window needs an equal, nonempty block of data-parallel ranks")
    width = dp_size // per_endpoint
    return [Ingress(url, i * width, width) for url in urls for i in range(per_endpoint)]


async def replay(
    ingresses: list[Ingress],
    model: str,
    turns: list[Turn],
    concurrency: int,
    *,
    progress: bool = False,
    routing: TraceRouting = TraceRouting.HASH,
    active_traces_per_replica: int | None = None,
    trace_priority: TracePriority = TracePriority.FIFO,
) -> dict:
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    occupied = asyncio.Semaphore(concurrency)
    done = {turn.key: asyncio.Event() for turn in turns}
    completed = []
    trace_times = defaultdict(float)

    endpoints = [slot.url.rstrip("/") + "/v1/completions" for slot in ingresses]
    admissions: list[list[str]] = [[] for _ in endpoints]
    trace_windows: list[asyncio.Semaphore] = []
    trace_turns: dict[str, list[Turn]] = defaultdict(list)
    if active_traces_per_replica is not None:
        if active_traces_per_replica < 1:
            raise ValueError("active_traces_per_replica must be positive")
        roots = {turn.key: turn.root for turn in turns}
        for turn in turns:
            if any(roots[parent] != turn.root for parent in turn.predecessors):
                raise ValueError("Trace windows require dependencies to stay within a trace tree")
            trace_turns[turn.root].append(turn)
        trace_windows = [asyncio.Semaphore(active_traces_per_replica) for _ in endpoints]
    trace_order = list(trace_turns)
    if trace_priority is TracePriority.CRITICAL_PATH:
        if not trace_windows:
            raise ValueError("Critical-path priority requires a bounded trace window")
        path_budgets = critical_path_budgets(turns)
        trace_order.sort(key=path_budgets.__getitem__, reverse=True)
    async with httpx.AsyncClient(timeout=600, limits=limits, trust_env=False) as client:
        start = time.monotonic()

        async def dispatch(turn: Turn, target_rank: int | None = None) -> None:
            for parent in turn.predecessors:
                await done[parent].wait()
            async with occupied:
                sent = time.monotonic() - start
                replica = routing.replica(turn, len(endpoints))
                headers = {"X-Session-ID": turn.affinity, "X-Request-ID": turn.request_id}
                if target_rank is not None:
                    headers["X-Data-Parallel-Rank"] = str(target_rank)
                response = await client.post(
                    endpoints[replica],
                    headers=headers,
                    json={
                        "model": model,
                        "prompt": turn.prompt,
                        "max_tokens": turn.output_tokens,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "seed": 42,
                        "ignore_eos": True,
                        "stream": False,
                    },
                )
                finished = time.monotonic() - start
                if response.is_error:
                    raise RuntimeError(f"{turn.request_id} returned HTTP {response.status_code}")
                usage = response.json()["usage"]
                if (usage["prompt_tokens"], usage["completion_tokens"]) != (len(turn.prompt), turn.output_tokens):
                    raise RuntimeError(
                        f"{turn.request_id} returned token counts "
                        f"{usage['prompt_tokens']}/{usage['completion_tokens']} instead of "
                        f"{len(turn.prompt)}/{turn.output_tokens}"
                    )
                completed.append(
                    {
                        "request_id": turn.request_id,
                        "trace": turn.affinity,
                        "replica": replica,
                        "target_rank": target_rank,
                        "input_tokens": len(turn.prompt),
                        "sent_seconds": sent,
                        "completed_seconds": finished,
                        "output_tokens": turn.output_tokens,
                    }
                )
                trace_times[turn.root] = max(trace_times[turn.root], finished)
                done[turn.key].set()
                if progress and (len(completed) % 128 == 0 or len(completed) == len(turns)):
                    print(f"AGENTX_COHORT_PROGRESS {len(completed)}/{len(turns)} turns in {finished:.2f} s", flush=True)

        async def dispatch_trace(root_turns: list[Turn]) -> None:
            replica = routing.replica(root_turns[0], len(endpoints))
            async with trace_windows[replica], asyncio.TaskGroup() as trace_group:
                rank = ingresses[replica].target_rank(len(admissions[replica]))
                admissions[replica].append(root_turns[0].affinity)
                for turn in root_turns:
                    trace_group.create_task(dispatch(turn, rank))

        async with asyncio.TaskGroup() as group:
            if trace_windows:
                for root in trace_order:
                    group.create_task(dispatch_trace(trace_turns[root]))
            else:
                for turn in turns:
                    group.create_task(dispatch(turn))
    makespan = max(trace_times.values())
    output_tokens = sum(item["output_tokens"] for item in completed)
    return {
        "makespan_seconds": makespan,
        "completed_traces": len(trace_times),
        "completed_turns": len(completed),
        "output_tokens": output_tokens,
        "output_tokens_per_second": output_tokens / makespan,
        "admissions": admissions,
        "requests": completed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--url", action="append", help="Repeat for multiple trace-affine replicas")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--routing", type=TraceRouting, choices=list(TraceRouting), default=TraceRouting.HASH)
    parser.add_argument("--active-traces-per-replica", type=int)
    parser.add_argument("--trace-cost-hints", type=Path)
    parser.add_argument("--vllm-dp-size", type=int, help="Data-parallel ranks behind each vLLM URL")
    parser.add_argument("--windows", type=int, help="Logical trace windows across the vLLM endpoints")
    parser.add_argument("--copies", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--namespace", default="makespan-1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.copies < 1 or args.concurrency < 1:
        parser.error("--copies and --concurrency must be positive")
    turns, result = freeze_turns(args.bundle, args.copies, args.namespace)
    result.update(concurrency=args.concurrency, namespace=args.namespace, model=args.model)
    if args.url:
        if (args.windows is None) != (args.vllm_dp_size is None):
            parser.error("Specify --vllm-dp-size and --windows together")
        if (args.trace_cost_hints or args.windows is not None) and args.active_traces_per_replica is None:
            parser.error("Bounded trace windows are required with timing hints or explicit vLLM routing")
        ingresses = (
            vllm_ingresses(args.url, args.vllm_dp_size, args.windows)
            if args.windows is not None
            else [Ingress(url) for url in args.url]
        )
        ordered, cost_pin = ordered_turns(turns, args.trace_cost_hints)
        result.update(
            routing=args.routing.value,
            active_traces_per_replica=args.active_traces_per_replica,
            trace_priority="historical-cost" if cost_pin else "fifo",
            trace_cost_hints_sha256=cost_pin,
            model_revision=MODEL_REVISION,
            vllm_dp_size=args.vllm_dp_size,
            endpoint_count=len(args.url),
        )
        result.update(
            asyncio.run(
                replay(
                    ingresses,
                    args.model,
                    ordered,
                    args.concurrency,
                    routing=args.routing,
                    active_traces_per_replica=args.active_traces_per_replica,
                    progress=True,
                )
            )
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "requests"}, sort_keys=True))


if __name__ == "__main__":
    main()
