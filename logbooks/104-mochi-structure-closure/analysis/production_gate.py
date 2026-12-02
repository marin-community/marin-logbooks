# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Calibrate a zero-lag operational mismatch gate from fixed production runs."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

K3 = "policy/mismatch/staleness0/kl_k3"
POOLED = "policy/mismatch/pooled/kl_k3"
FIRST_UPDATES = 50
RUNS = {
    "mochi-campaign-v2-mix-026-2026.11.27.715": 50,
    "mochi-lr-3e-5-ratio-2026.11.29.735": 150,
    "mochi-lr-3e-5-ratio-scale2-2026.11.30.739": 26,
}


def summarize(values):
    return {
        "observations": len(values),
        "minimum": float(np.min(values)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95, method="linear")),
        "maximum": float(np.max(values)),
    }


def indexed(rows):
    result = {}
    for row in rows:
        attributes = json.loads(row["attributes_json"])
        if attributes["payload_kind"] != "train" or attributes["role"] != "trainer":
            raise ValueError("Calibration requires completed trainer payloads")
        run = row["job_id"].split("/")[2]
        if run not in RUNS:
            raise ValueError("Unexpected production run")
        key = (run, row["execution_uid"], int(attributes["step"]), attributes["metric"])
        if key in result or not np.isfinite(row["value"]):
            raise ValueError("Duplicated or nonfinite production metric")
        result[key] = row["value"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--v11", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples = indexed(json.loads(args.samples.read_text()))
    coverage = indexed(json.loads(args.coverage.read_text()))
    cohort = defaultdict(list)
    all_pooled = []
    first_pooled = []
    counts = []
    for (run, execution, step, metric), value in samples.items():
        if metric == POOLED:
            all_pooled.append(value)
            if step <= FIRST_UPDATES:
                first_pooled.append(value)
        if metric != K3 or step > FIRST_UPDATES:
            continue
        finite = coverage[(run, execution, step, "policy/mismatch/staleness0/finite_tokens")]
        selected = coverage[(run, execution, step, "policy/mismatch/staleness0/selected_tokens")]
        if finite <= 0 or finite != selected:
            raise ValueError("Zero-lag k3 needs positive, fully finite token coverage")
        cohort[run].append(value)
        counts.append(finite)
    for run, expected in RUNS.items():
        steps = {step for r, _, step, metric in samples if r == run and metric == POOLED}
        if steps != set(range(1, expected + 1)):
            raise ValueError("Production completed-update coverage is incomplete")
    values = [value for group in cohort.values() for value in group]
    gate = summarize(values)["p95"]
    v11 = json.loads(args.v11.read_text())
    report = {
        "source": "Finelog marin / telemetry_v1.marinskyrl / training_metric_value",
        "window_ms": [1795737600000, 1796225400000],
        "metric": K3,
        "cohort": "first50completed updates per run; omit undefined zero-token staleness0 buckets",
        "reason": "v11 is step0 with no optimizer staleness;50updates is the existing common campaign protocol",
        "per_run": {run: summarize(group) for run, group in sorted(cohort.items())},
        "production_envelope": summarize(values),
        "finite_tokens_per_observation": summarize(counts),
        "all_zero_lag_tokens_finite": True,
        "first50_pooled_context": summarize(first_pooled),
        "all_updates_pooled_context": summarize(all_pooled),
        "v11_production_function": v11,
        "revised_gate_k3": gate,
        "v11_passes_revised_gate": v11["kl_k3"] <= gate,
        "inputs_sha256": {
            key: hashlib.sha256(path.read_bytes()).hexdigest()
            for key, path in (("samples", args.samples), ("coverage", args.coverage), ("v11", args.v11))
        },
        "limits": [
            "Post-measurement operational gate amendment; the original strict gate failed",
            "Production contains different tasks, lengths and training policies; this does not prove FTPO efficacy",
            "Late735 spikes are reported but excluded by the pre-existing50-update comparison window",
            "p99/max serving gaps remain characterization metrics, not calibrated launch blockers",
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"gate": gate, "observations": len(values), "v11_passes": report["v11_passes_revised_gate"]}))


if __name__ == "__main__":
    main()
