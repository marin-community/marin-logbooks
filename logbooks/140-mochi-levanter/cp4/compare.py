# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check two local, unmodified CP4 benchmark receipts against the frozen comparison."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from experiments.post_training.mochi_levanter.check_throughput import TARGET, warm_throughput


def validate(arm: str, receipt: dict, archive: str, version: str) -> dict:
    """Check all six updates, then charge only the four warm unprofiled updates."""
    count, rate = warm_throughput(receipt)
    required = {
        "run": "mochi-levanter-capture-ppo-" + version,
        "top_k": 0,
        "context_parallel": 4,
        "packed_document_length": 32768,
        "microbatch_rows": 16,
        "profile_last_update": True,
        "archive": archive,
        "shadow_experts": None,
        "warmup": None,
        "full_attention_reference": None,
    }
    if arm == "control":
        required["pooled_transport_capacity_factor"] = 1.125
        forbidden = ["capacity_factor", "overflow_rounds"]
    else:
        required.update(capacity_factor=1.625, overflow_rounds={"rows_per_token": 4})
        forbidden = ["pooled_transport_capacity_factor"]
    for key, value in required.items():
        if receipt[key] != value:
            raise ValueError(f"{arm} unexpected {key}")
    if any(k in receipt for k in forbidden):
        raise ValueError(f"{arm}: inconsistent transport metadata")
    rows = receipt["updates"]
    if len(rows) != 6 or count != 4:
        raise ValueError(f"{arm}: expected six updates including cold and profiled steps")
    for r in rows:
        if r["packed_shape"] != [1, 16, 262144] or not math.isfinite(r["loss"]) or not 0 < r["grad_norm"] < math.inf:
            raise ValueError(f"{arm}: inconsistent update {r['step']}")
        if not (
            0 < r["peak_gib"] < math.inf and 0 <= r["compile_seconds"] < math.inf and 0 <= r["input_seconds"] < math.inf
        ):
            raise ValueError(f"{arm}: invalid timings or peak on update {r['step']}")
        if not math.isclose(r["tokens_per_second"], r["nonpadding"] / r["update_seconds"], rel_tol=1e-9):
            raise ValueError(f"{arm}: inconsistent throughput on update {r['step']}")
    warm = rows[1:-1]
    seconds = sum(r["update_seconds"] for r in warm)
    return dict(
        run=receipt["run"],
        warm_updates=count,
        input_tokens_per_second=rate,
        target_met=rate >= TARGET,
        target_tokens_per_second=sum(r["targets"] for r in warm) / seconds,
        warm_inputs=sum(r["nonpadding"] for r in warm),
        warm_targets=sum(r["targets"] for r in warm),
        warm_update_seconds=seconds,
        first_update_seconds=rows[0]["update_seconds"],
        profiled_update_seconds=rows[-1]["update_seconds"],
        peak_gib=max(r["peak_gib"] for r in rows),
        input_seconds=sum(r["input_seconds"] for r in rows),
        compile_seconds=sum(r["compile_seconds"] for r in rows),
    )


def compare(control: dict, candidate: dict, archive: str, versions: dict[str, str]) -> dict:
    """Pair by step, report each loss and norm difference, and vary the warm window."""
    if versions["control"] == versions["candidate"]:
        raise ValueError("Each arm requires a distinct version")
    metrics = {
        arm: validate(arm, r, archive, versions[arm]) for arm, r in [("control", control), ("candidate", candidate)]
    }
    pairs = []
    for a, b in zip(control["updates"], candidate["updates"], strict=True):
        for key in (
            "step",
            "input_step",
            "token_sha256",
            "nonpadding",
            "targets",
            "longest_document",
            "packed_shape",
            "dropped",
        ):
            if a[key] != b[key]:
                raise ValueError(f"Unmatched {key} at step {a['step']}")
        pairs.append(
            dict(
                step=a["step"],
                control_seconds=a["update_seconds"],
                candidate_seconds=b["update_seconds"],
                saved_seconds=a["update_seconds"] - b["update_seconds"],
                control_loss=a["loss"],
                candidate_loss=b["loss"],
                loss_delta=b["loss"] - a["loss"],
                control_norm=a["grad_norm"],
                candidate_norm=b["grad_norm"],
                grad_norm_relative_delta=b["grad_norm"] / a["grad_norm"] - 1,
            )
        )
    warm = pairs[1:-1]
    t0, t1 = [metrics[arm]["warm_update_seconds"] for arm in ("control", "candidate")]

    def gain(exclude):
        return ((t0 - exclude["control_seconds"]) / (t1 - exclude["candidate_seconds"]) - 1) * 100

    loo = [gain(p) for p in warm]
    return dict(
        arms=metrics,
        throughput_change_percent=(t0 / t1 - 1) * 100,
        warm_wall_change_percent=(t1 / t0 - 1) * 100,
        peak_gib_change=metrics["candidate"]["peak_gib"] - metrics["control"]["peak_gib"],
        warm_candidate_wins=sum(p["saved_seconds"] > 0 for p in warm),
        median_warm_seconds_saved=median(p["saved_seconds"] for p in warm),
        leave_one_out_throughput_change_percent=[min(loo), max(loo)],
        exact_loss_and_grad_norm=all(
            a["loss"] == b["loss"] and a["grad_norm"] == b["grad_norm"]
            for a, b in zip(control["updates"], candidate["updates"], strict=True)
        ),
        max_abs_loss_delta=max(abs(p["loss_delta"]) for p in pairs),
        max_relative_grad_norm_delta=max(abs(p["grad_norm_relative_delta"]) for p in pairs),
        pairs=pairs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--archive", required=True, help="Expected capture URI in both receipts")
    parser.add_argument("--control-version", default="2026.12.14.401")
    parser.add_argument("--candidate-version", default="2026.12.14.402")
    args = parser.parse_args()
    left = json.loads(args.control.read_bytes())
    if args.candidate is None:
        report = validate("control", left, args.archive, args.control_version)
    else:
        right = json.loads(args.candidate.read_bytes())
        report = compare(left, right, args.archive, dict(control=args.control_version, candidate=args.candidate_version))
    print(json.dumps(report, indent=2, allow_nan=False))
