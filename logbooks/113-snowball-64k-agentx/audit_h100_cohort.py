# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct the frozen AgentX cohort and audit both H100 result receipts."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from cohort_makespan import MODEL_REVISION, TraceRouting, Turn, critical_path_budgets, freeze_turns, ordered_turns


def peak_overlap(intervals: list[tuple[float, float]]) -> int:
    boundaries = [(time, change) for begin, end in intervals for time, change in ((begin, 1), (end, -1))]
    active = peak = 0
    for _, change in sorted(boundaries):
        active += change
        peak = max(peak, active)
    return peak


def audit_arm(result: dict, turns: list[Turn], cohort: dict, replicas: int) -> dict:
    requests = {row["request_id"]: row for row in result["requests"]}
    expected = {turn.request_id for turn in turns}
    assert set(requests) == expected and len(result["requests"]) == len(expected), "Unexpected request membership"
    assert result["cohort_sha256"] == cohort["cohort_sha256"], "Unexpected receipt digest"
    assert result["completed_turns"] == cohort["turns"]
    assert result["completed_traces"] == cohort["root_traces"]
    assert result["output_tokens"] == cohort["output_tokens"]
    assert math.isclose(result["makespan_seconds"], max(row["completed_seconds"] for row in requests.values()))
    assert math.isclose(result["output_tokens_per_second"], cohort["output_tokens"] / result["makespan_seconds"])

    routing = TraceRouting(result["routing"])
    by_key = {turn.key: turn for turn in turns}
    intervals = []
    replica_traces = defaultdict(lambda: defaultdict(list))
    for turn in turns:
        row = requests[turn.request_id]
        begin, end = row["sent_seconds"], row["completed_seconds"]
        assert 0 <= begin < end < math.inf, "Invalid timing interval"
        assert row["output_tokens"] == turn.output_tokens and row["trace"] == turn.affinity, "Request payload mismatch"
        assert row["replica"] == routing.replica(turn, replicas), "Request routed to the wrong replica"
        for parent in turn.predecessors:
            assert requests[by_key[parent].request_id]["completed_seconds"] <= begin, "A turn preceded its dependency"
        intervals.append((begin, end))
        replica_traces[row["replica"]][turn.root].append((begin, end))

    peak_requests = peak_overlap(intervals)
    assert peak_requests <= cohort["concurrency"], "Client concurrency exceeded"
    peak_traces = {
        replica: peak_overlap(
            [(min(start for start, _ in trace), max(end for _, end in trace)) for trace in traces.values()]
        )
        for replica, traces in replica_traces.items()
    }
    trace_limit = result.get("active_traces_per_replica")
    if trace_limit is not None:
        assert max(peak_traces.values()) <= trace_limit, "Configured trace admission limit exceeded"
    return {
        "makespan_seconds": result["makespan_seconds"],
        "output_tokens_per_second": result["output_tokens_per_second"],
        "peak_requests": peak_requests,
        "peak_traces_by_ingress": peak_traces,
    }


def audit_matched(native: dict, vllm: dict, turns: list[Turn], replicas: int, width: int, hints: Path | None) -> None:
    """Reconstruct ordered windows, including the rank hint of every vLLM request."""
    for key in ("routing", "active_traces_per_replica", "trace_priority", "trace_cost_hints_sha256", "admissions"):
        assert native[key] == vllm[key], f"Mismatched scheduling for {key}"
    assert native["active_traces_per_replica"] is not None
    ordered, digest = ordered_turns(turns, hints)
    assert digest == native["trace_cost_hints_sha256"], "Unexpected timing hints"
    if native["trace_priority"] == "critical-path":
        assert hints is None
        budgets = critical_path_budgets(turns)
        ordered = sorted(turns, key=lambda turn: budgets[turn.root], reverse=True)
    else:
        assert native["trace_priority"] == ("historical-cost" if digest else "fifo")
    routing = TraceRouting(native["routing"])
    expected = [[] for _ in range(replicas)]
    ranks = {}
    windows_per_endpoint = replicas // vllm.get("endpoint_count", 1)
    for turn in ordered:
        slot = routing.replica(turn, replicas)
        if turn.root not in ranks:
            ranks[turn.root] = slot % windows_per_endpoint * width + len(expected[slot]) % width
            expected[slot].append(turn.affinity)
    assert native["admissions"] == expected, "Unexpected trace order"
    payloads = {turn.request_id: turn for turn in turns}
    for result in (native, vllm):
        for row in result["requests"]:
            turn = payloads[row["request_id"]]
            assert row["input_tokens"] == len(turn.prompt)
            assert row["target_rank"] == (ranks[turn.root] if result is vllm else None), "Session affinity changed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Restored, frozen AgentX bundle")
    parser.add_argument("--result", type=Path, required=True, help="Extracted agentx-makespan result directory")
    parser.add_argument("--cohort-sha256", required=True)
    parser.add_argument("--vllm-release", required=True)
    parser.add_argument("--trace-cost-hints", type=Path)
    parser.add_argument("--accelerator", choices=("h100", "b200", "gb200"), default="h100")
    parser.add_argument("--matched-scheduling", action="store_true")
    parser.add_argument("--concurrency", type=int, default=128)
    args = parser.parse_args()

    cohort = json.loads((args.result / "cohort.json").read_text())
    assert cohort["cohort_sha256"] == args.cohort_sha256, "Unexpected cohort pin"
    assert cohort["model_revision"] == MODEL_REVISION
    size = 4 if args.accelerator == "gb200" else 8
    assert len(cohort["devices"]) == size and all(
        args.accelerator.upper() in device.split(",")[0].split() for device in cohort["devices"]
    )
    assert cohort["concurrency"] == args.concurrency
    assert cohort.get("matched_scheduling", False) == args.matched_scheduling, "Unexpected comparison design"
    turns, expected_cohort = freeze_turns(args.bundle, cohort["copies_per_trace"], cohort["namespace"])
    assert all(cohort[key] == value for key, value in expected_cohort.items()), "Frozen cohort metadata mismatch"

    native = json.loads((args.result / "native/result.json").read_text())
    vllm = json.loads((args.result / "vllm/result.json").read_text())
    assert native["backend"] == "native" and vllm["backend"] == "vllm"
    assert vllm["vllm_release"] == args.vllm_release, "Unexpected vLLM wheel"
    if args.trace_cost_hints:
        assert native.get("trace_priority") == "historical-cost"
        assert hashlib.sha256(args.trace_cost_hints.read_bytes()).hexdigest() == native.get("trace_cost_hints_sha256")
    assert native["gpus_per_native_replica"] in (4, 8)
    width = native["gpus_per_native_replica"]
    replicas = size // width
    if args.matched_scheduling:
        audit_matched(native, vllm, turns, replicas, width, args.trace_cost_hints)
    summaries = {
        "native": audit_arm(native, turns, cohort, replicas),
        "vllm": audit_arm(vllm, turns, cohort, replicas if args.matched_scheduling else 1),
    }

    comparison = json.loads((args.result / "comparison.json").read_text())
    for result in (native, vllm):
        arm_summary = {key: value for key, value in result.items() if key != "requests"}
        assert arm_summary == comparison["arms"][result["backend"]]
    native_seconds = summaries["native"]["makespan_seconds"]
    vllm_seconds = summaries["vllm"]["makespan_seconds"]
    assert math.isclose(native_seconds / vllm_seconds, comparison["native_over_vllm_makespan"])
    print(
        json.dumps(
            {
                "cohort_sha256": cohort["cohort_sha256"],
                "turns_per_arm": cohort["turns"],
                "tokens_per_arm": cohort["output_tokens"],
                "native_makespan_reduction_percent": 100 * (1 - native_seconds / vllm_seconds),
                "arms": summaries,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
