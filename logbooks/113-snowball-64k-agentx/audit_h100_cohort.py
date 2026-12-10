# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct the frozen AgentX cohort and audit both H100 result receipts."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from cohort_makespan import MODEL_REVISION, TraceRouting, Turn, freeze_turns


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Restored, frozen AgentX bundle")
    parser.add_argument("--result", type=Path, required=True, help="Extracted agentx-makespan result directory")
    parser.add_argument("--cohort-sha256", required=True)
    parser.add_argument("--vllm-release", required=True)
    parser.add_argument("--trace-cost-hints", type=Path)
    args = parser.parse_args()

    cohort = json.loads((args.result / "cohort.json").read_text())
    assert cohort["cohort_sha256"] == args.cohort_sha256, "Unexpected cohort pin"
    assert cohort["model_revision"] == MODEL_REVISION
    assert len(cohort["devices"]) == 8 and all("H100" in device for device in cohort["devices"])
    assert cohort["concurrency"] == 128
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
    summaries = {
        "native": audit_arm(native, turns, cohort, 8 // native["gpus_per_native_replica"]),
        "vllm": audit_arm(vllm, turns, cohort, 1),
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
