# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Analyze completed scoring-only receipts without allocating accelerators."""

import argparse
import json
from pathlib import Path

import numpy as np
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from skyrl_train.mismatch_probe.archive import read_frozen_probe

from experiments.post_training.mismatch_probe.metrics import prompt_cluster_bootstrap
from experiments.post_training.mismatch_probe.report import ComparisonRows
from experiments.post_training.structure_closure.numerics_diag import ARCHIVE, GPUS_PER_TASK, NUM_TASKS
from experiments.post_training.structure_closure.numerics_routing import decode_traces

ROOT = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/qualification/numerics-diag-20261202-v1"
MAX_OBJECT_BYTES = 128 * 2**20
ROUTE_PHASES = (
    "policy_native",
    "policy_full_repeat1",
    "policy_full_repeat2",
    "reference_native",
    "reference_response",
    "reference_full",
    "reference_fixed_mixture",
)


def object_bytes(uri: str) -> bytes:
    filesystem, key = filesystem_for(uri)
    with filesystem.open(key, "rb") as source:
        content = source.read(MAX_OBJECT_BYTES + 1)
    if len(content) > MAX_OBJECT_BYTES:
        raise ValueError(f"Diagnostic object exceeds128MiB: {uri}")
    return content


def route_statistics(root: str) -> dict:
    result = {}
    for phase in ROUTE_PHASES:
        count = ordered_count = set_count = 0
        weight_differences = []
        for rank in range(NUM_TASKS * GPUS_PER_TASK):
            baseline_prefix = f"{root}/policy_response/rank-{rank}"
            phase_prefix = f"{root}/{phase}/rank-{rank}"
            baseline_meta = json.loads(object_bytes(baseline_prefix + ".json"))
            phase_meta = json.loads(object_bytes(phase_prefix + ".json"))
            for field in ("sample_positions", "sequence_lengths", "local_layers"):
                if baseline_meta[field] != phase_meta[field]:
                    raise ValueError(f"Full-route row identity differs in {phase}/rank{rank}/{field}")
            baseline = decode_traces(object_bytes(baseline_prefix + ".npz"))
            target = decode_traces(object_bytes(phase_prefix + ".npz"))
            if baseline.keys() != target.keys():
                raise ValueError("Scoring phases own different router layers")
            for layer, baseline_calls in baseline.items():
                for actual, expected in zip(target[layer], baseline_calls, strict=True):
                    left, right = actual.experts.numpy(), expected.experts.numpy()
                    if left.shape != right.shape:
                        raise ValueError("Scoring phases have different full-route token counts")
                    ordered = np.all(left == right, axis=-1)
                    count += len(ordered)
                    ordered_count += int(ordered.sum())
                    set_count += int(np.all(np.sort(left, axis=-1) == np.sort(right, axis=-1), axis=-1).sum())
                    if ordered.any():
                        delta = np.abs(actual.mixture.numpy()[ordered] - expected.mixture.numpy()[ordered])
                        weight_differences.append(delta.max(axis=-1))
        differences = np.concatenate(weight_differences)
        result[phase] = {
            "token_layer_rows": count,
            "ordered_matches": ordered_count,
            "set_matches": set_count,
            "mixture_compared_rows": len(differences),
            "mixture_exact_rows": int(np.count_nonzero(differences == 0)),
            "mixture_max_component_gap_p99": float(np.percentile(differences, 99)),
            "mixture_max_component_gap_max": float(differences.max()),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    receipt = json.loads(object_bytes(ROOT + "/receipt.json"))
    if not receipt["passed"] or receipt["new_generations"] != 0 or receipt["optimizer_updates"] != 0:
        raise ValueError("Expected a completed scoring-only diagnostic with no generation or updates")
    frozen = read_frozen_probe(ARCHIVE)
    scores = json.loads(object_bytes(ROOT + "/scores.json"))
    if len(frozen.probes) != 64 or frozen.manifest.probe_hash != receipt["probe_hash"]:
        raise ValueError("Scoring diagnostic changed the sealed64-answer panel")
    masks = [row.loss_mask for row in frozen.probes]
    comparisons = {}
    for label in receipt["comparisons"]:
        target, reference = label.split("_vs_")
        rows = ComparisonRows(scores[target], scores[reference], masks)
        bootstrap = prompt_cluster_bootstrap(
            [row.prompt_id for row in frozen.probes],
            rows.metrics,
            seed=frozen.manifest.bootstrap_seed,
            draws=1000,
        )
        comparisons[label] = {
            "metrics": {key: bootstrap.point[key] for key in ("tokens", "k3", "abs_p99", "abs_max")},
            "ci95": {key: bootstrap.intervals[key] for key in ("k3", "abs_p99", "abs_max")},
        }
    report = {
        "receipt": receipt,
        "bootstrap": {"draws": 1000, "seed": frozen.manifest.bootstrap_seed, "cluster": "prompt_id"},
        "comparisons": comparisons,
        "full_route_comparisons_against_policy_response": route_statistics(ROOT),
        "limits": [
            "PP2 forward-only scores do not qualify PP24 training",
            "Historical generation-time prompt routes and mixture weights are unavailable",
            "Independent same-state optimizer-update repeat remains unmeasured",
        ],
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "comparisons": comparisons}))


if __name__ == "__main__":
    main()
