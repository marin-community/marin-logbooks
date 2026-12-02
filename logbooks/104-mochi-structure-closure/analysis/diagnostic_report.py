# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Analyze completed scoring-only receipts without allocating accelerators."""

import argparse
import io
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

MAX_OBJECT_BYTES = 128 * 2**20


def object_bytes(uri: str) -> bytes:
    filesystem, key = filesystem_for(uri)
    with filesystem.open(key, "rb") as source:
        content = source.read(MAX_OBJECT_BYTES + 1)
    if len(content) > MAX_OBJECT_BYTES:
        raise ValueError(f"Diagnostic object exceeds128MiB: {uri}")
    return content


def route_statistics(root: str, phases: list[str]) -> dict:
    result = {}
    for phase in phases:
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


def capacity_statistics(root: str, phases: list[str]) -> dict:
    receipts = [
        json.loads(object_bytes(f"{root}/{phase}/rank-{rank}.json"))
        for phase in phases
        for rank in range(NUM_TASKS * GPUS_PER_TASK)
    ]
    margins = [row["gpu_headroom_fraction"] for row in receipts]
    host_fractions = [row["cgroup"]["peak_bytes"] / row["cgroup"]["limit_bytes"] for row in receipts]
    return {
        "rank_phase_receipts": len(receipts),
        "all_passed": min(margins) >= 0.10 and max(host_fractions) <= 0.90,
        "minimum_gpu_headroom_fraction": min(margins),
        "maximum_gpu_peak_reserved_bytes": max(row["gpu_peak_reserved_bytes"] for row in receipts),
        "maximum_cgroup_peak_bytes": max(row["cgroup"]["peak_bytes"] for row in receipts),
        "maximum_cgroup_fraction": max(host_fractions),
    }


def serving_route_statistics(root: str, probes) -> dict:
    with np.load(io.BytesIO(object_bytes(root + "/serving1-routes.npz")), allow_pickle=False) as source:
        bank = {key: source[key] for key in source.files}
    with np.load(io.BytesIO(object_bytes(root + "/serving2-routes.npz")), allow_pickle=False) as repeat:
        if set(bank) != set(repeat.files) or set(bank) != {f"sample{index}" for index in range(64)}:
            raise ValueError("Serving route banks changed the panel")
        repeat_count = repeat_matches = 0
        for key, values in bank.items():
            probe = probes[int(key.removeprefix("sample"))]
            expected_shape = (len(probe.prompt_token_ids) + len(probe.vllm_output_ids), 48, 8)
            if values.shape != expected_shape or values.shape != repeat[key].shape:
                raise ValueError("Serving repeats changed full-route lengths")
            matched = np.all(values[:-1] == repeat[key][:-1], axis=-1)
            repeat_count += matched.size
            repeat_matches += int(matched.sum())
    result = {"serving_repeat": {"rows": repeat_count, "ordered_matches": repeat_matches}}
    for phase in ("policy_response", "policy_fresh_full"):
        count = matched_count = response_count = response_matches = 0
        seen = set()
        for rank in range(NUM_TASKS * GPUS_PER_TASK):
            prefix = f"{root}/{phase}/rank-{rank}"
            metadata = json.loads(object_bytes(prefix + ".json"))
            traces = decode_traces(object_bytes(prefix + ".npz"))
            for layer, calls in traces.items():
                for position, call in zip(metadata["sample_positions"], calls, strict=True):
                    if (position, layer) in seen:
                        raise ValueError("Megatron route audit contains duplicate sample/layer pairs")
                    seen.add((position, layer))
                    expected = bank[f"sample{position}"][:, layer, :]
                    if call.experts.shape != expected.shape:
                        raise ValueError("Serving and Megatron full-route positions disagree")
                    matched = np.all(call.experts.numpy()[:-1] == expected[:-1], axis=-1)
                    count += matched.size
                    matched_count += int(matched.sum())
                    response = matched[len(probes[position].prompt_token_ids) - 1 :]
                    response_count += response.size
                    response_matches += int(response.sum())
        if seen != {(position, layer) for position in range(64) for layer in range(48)}:
            raise ValueError("Megatron full-route audit is missing sample/layer pairs")
        result[phase] = {
            "full_prediction_rows": count,
            "full_ordered_matches": matched_count,
            "response_prediction_rows": response_count,
            "response_ordered_matches": response_matches,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    receipt = json.loads(object_bytes(args.root + "/receipt.json"))
    if not receipt["passed"] or receipt["new_generations"] != 0 or receipt["optimizer_updates"] != 0:
        raise ValueError("Expected a completed scoring-only diagnostic with no generation or updates")
    frozen = read_frozen_probe(ARCHIVE)
    scores = json.loads(object_bytes(args.root + "/scores.json"))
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
    scoring_phases = sorted(phase for phase in scores if phase.startswith(("policy_", "reference_", "rounded_")))
    report = {
        "receipt": receipt,
        "bootstrap": {"draws": 1000, "seed": frozen.manifest.bootstrap_seed, "cluster": "prompt_id"},
        "comparisons": comparisons,
        "forward_scoring_capacity": capacity_statistics(args.root, scoring_phases),
        "full_route_comparisons_against_policy_response": route_statistics(
            args.root,
            [phase for phase in scoring_phases if phase != "policy_response"],
        ),
        "limits": [
            "PP2 forward-only scores do not qualify PP24 training",
            "Historical generation-time prompt routes and mixture weights are unavailable",
            "Independent same-state optimizer-update repeat remains unmeasured",
        ],
    }
    if "serving1" in scores:
        report["fresh_serving_route_audit"] = serving_route_statistics(args.root, frozen.probes)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "comparisons": comparisons}))


if __name__ == "__main__":
    main()
