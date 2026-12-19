# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit a matched pair from independent native and vLLM endpoint pools."""

import argparse
import json
from pathlib import Path

from audit_h100_cohort import audit_arm, audit_matched
from cohort_makespan import MODEL, MODEL_REVISION, freeze_turns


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
    args = parser.parse_args()
    report = audit_pool_pair(
        args.bundle,
        json.loads(args.native.read_text()),
        json.loads(args.vllm.read_text()),
        args.cohort_sha256,
        args.trace_cost_hints,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
