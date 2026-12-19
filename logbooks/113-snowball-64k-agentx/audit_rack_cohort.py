# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit a matched pair from independent native and vLLM endpoint pools."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from audit_h100_cohort import audit_arm, audit_matched
from cohort_makespan import MODEL, MODEL_REVISION, freeze_turns


def audit_rack_placement(native: dict, vllm: dict, trays: int, vllm_release: str) -> None:
    """Check both arms used the same ordered GB200 trays in one observed NVLink domain."""
    assert native["nvlink_fabric"] and native["nvlink_fabric"] == vllm["nvlink_fabric"]
    assert native["backend"] == "native" and vllm["backend"] == "vllm"
    assert native["gpus_per_native_replica"] == vllm["vllm_dp_size"] == 4
    assert vllm["vllm_release"] == vllm_release, "Unexpected vLLM release"
    for result in (native, vllm):
        assert result["trays"] == result["endpoint_count"] == len(result["endpoints"]) == trays
        assert result["accelerator"] == "gb200" and result["matched_scheduling"]
    native_hosts = [urlsplit(url).hostname for url in native["endpoints"]]
    assert None not in native_hosts and len(set(native_hosts)) == trays
    assert native_hosts == [urlsplit(url).hostname for url in vllm["endpoints"]], "GB200 placement changed"


def audit_pool_pair(bundle: Path, native: dict, vllm: dict, pin: str, hints: Path | None) -> dict:
    """Check a frozen cohort served through rank-local workers and vLLM DP endpoints."""
    turns, cohort = freeze_turns(bundle, native["copies_per_trace"], native["namespace"])
    assert cohort["cohort_sha256"] == pin, "Unexpected cohort pin"
    for arm in (native, vllm):
        assert all(arm[key] == value for key, value in cohort.items()), "Unexpected corpus or token budget"
        assert arm["model_revision"] == MODEL_REVISION and arm["model"] == MODEL
    assert native["namespace"] == vllm["namespace"] and native["concurrency"] == vllm["concurrency"]
    cohort["concurrency"] = native["concurrency"]
    replicas = native["endpoint_count"]
    total = vllm["endpoint_count"] * vllm["vllm_dp_size"]
    assert native["vllm_dp_size"] is None and replicas % vllm["endpoint_count"] == 0
    assert total % replicas == 0, "Each logical window must contain an equal number of ranks"
    audit_matched(native, vllm, turns, replicas, total // replicas, hints)
    return {
        "cohort_sha256": pin,
        "logical_windows": replicas,
        "vllm_dp_ranks": total,
        "native": audit_arm(native, turns, cohort, replicas),
        "vllm": audit_arm(vllm, turns, cohort, replicas),
        "native_makespan_reduction_percent": 100 * (1 - native["makespan_seconds"] / vllm["makespan_seconds"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--vllm", type=Path, required=True)
    parser.add_argument("--cohort-sha256", required=True)
    parser.add_argument("--trace-cost-hints", type=Path)
    parser.add_argument("--trays", type=int, help="Audit a GB200 gang's placement across both arms")
    parser.add_argument("--vllm-release")
    args = parser.parse_args()
    if (args.trays is None) != (args.vllm_release is None):
        parser.error("Specify --trays and --vllm-release together")
    native = json.loads(args.native.read_text())
    vllm = json.loads(args.vllm.read_text())
    if args.trays is not None:
        audit_rack_placement(native, vllm, args.trays, args.vllm_release)
    report = audit_pool_pair(args.bundle, native, vllm, args.cohort_sha256, args.trace_cost_hints)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
