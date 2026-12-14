# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare the worker-time replay to elapsed 1+2 time and price a single 1+9 plan."""

import argparse
import json
import statistics
from pathlib import Path

import yaml


def wall_splits(observed):
    """Disjoint intervals from first GPU worker start. The training timer includes the evaluation drain."""
    steps = observed["steps"]
    job = observed["job"]
    clock = observed["clock"]
    span = clock["training_end"] - clock["first_publish"]
    elapsed = sum(s["total"] for s in steps)
    drain = sum(s["drain"] for s in steps)
    evaluation = sum(s["evaluation"] for s in steps) - drain
    checkpoints = sum(s["checkpoint"] for s in steps)
    cold = steps[0]["compile"] or 0
    training = elapsed - evaluation - drain - checkpoints - cold
    assert all(s["total"] >= s["evaluation"] >= s["drain"] >= 0 for s in steps)
    assert training > 0 and min(evaluation, checkpoints) >= 0
    first_batch = job["to_first_dispatch_s"]
    startup = job["startup_to_sync_s"]
    assert first_batch >= startup
    teardown = job.get("teardown_s")
    return dict(
        through=len(steps),
        startup_s=startup,
        initial_eval_and_first_dispatch_s=first_batch - startup,
        training_s=training,
        cold_compile_s=cold,
        checkpoint_s=checkpoints,
        drain_s=drain,
        eval_after_drain_s=evaluation,
        between_steps_s=span - elapsed,
        teardown_s=teardown,
        measured_wall_s=first_batch + span + (teardown or 0),
    )


def budget(observed, replay, *, gpu_s, coordinator_s, queue_s, startup_extra_s, cold_s):
    """Use separate train and drain ratios. Never infer unobserved checkpoint or teardown cost from zero."""
    n = replay["observed_through"]
    total = replay["forecast_updates"]
    mid = total // 2
    assert observed["attempt"] == replay["attempt"] and len(observed["steps"]) == n
    assert n in (4, mid, total) and total == 24
    assert min(queue_s, startup_extra_s, cold_s) >= 0
    assert min(gpu_s, coordinator_s) > 0 and queue_s < coordinator_s
    phases = wall_splits(observed)
    small, large = sorted((x for x in replay["estimates"] if x["workers"] == 32), key=lambda x: x["racks"])
    assert (small["racks"], large["racks"]) == (3, 10)
    assert large["machine_slots"] == small["machine_slots"] == 224
    predicted = small["median_s"]
    train_s = predicted[{4: "through_four_s", mid: "through_midpoint_s", total: "training_s"}[n]]
    drains = n // mid
    observed_drains = [c["first_drain_s"] + (c["final_drain_s"] if drains == 2 else 0) for c in small["cases"]]
    drain_s = statistics.median(observed_drains) if drains else None
    train_ratio = phases["training_s"] / train_s
    drain_ratio = phases["drain_s"] / drain_s if drain_s else None
    fixed = dict(
        startup_s=phases["startup_s"] + startup_extra_s,
        initial_eval_and_first_dispatch_s=phases["initial_eval_and_first_dispatch_s"],
        eval_after_drain_s=phases["eval_after_drain_s"] * 2 / drains
        if drains
        else phases["initial_eval_and_first_dispatch_s"] * 2,
        checkpoint_s=phases["checkpoint_s"] * 2 / drains if drains else None,
        between_steps_s=max(0, phases["between_steps_s"]) * total / n,
        teardown_s=phases["teardown_s"],
        cold_compile_allowance_s=cold_s,
    )
    overhead = sum(v for v in fixed.values() if v is not None)
    limit = min(gpu_s, coordinator_s - queue_s)

    def scenario(train_scale, drain_scale):
        trials = [
            dict(
                seed=c["seed"],
                training_s=c["training_s"] * train_scale,
                first_drain_s=c["first_drain_s"] * drain_scale,
                last_drain_s=c["final_drain_s"] * drain_scale,
            )
            for c in large["cases"]
        ]
        times = []
        for case in trials:
            wall = overhead + case["training_s"] + case["first_drain_s"] + case["last_drain_s"]
            case["total_s"] = wall
            case["headroom_s"] = limit - wall
            times.append(wall)
        median = statistics.median(times)
        return dict(
            training_scale=train_scale,
            drain_scale=drain_scale,
            trials=trials,
            min_s=min(times),
            median_s=median,
            max_s=max(times),
            median_gb200h=640 * median / 3600,
            median_headroom_s=limit - median,
            min_headroom_s=limit - max(times),
            over_limit=sum(t > limit for t in times),
        )

    return dict(
        attempt=replay["attempt"],
        commit=replay["commit"],
        observed=phases,
        small_model=dict(training_s=train_s, drain_s=drain_s, train_ratio=train_ratio, drain_ratio=drain_ratio),
        limits=dict(gpu_s=gpu_s, coordinator_s=coordinator_s, charged_before_workers_s=queue_s, effective_s=limit),
        projected_overhead=fixed,
        unmeasured=[k for k, v in fixed.items() if v is None],
        incomplete=n != total or phases["teardown_s"] is None,
        raw=scenario(1, 1),
        scaled=scenario(train_ratio, drain_ratio if drain_ratio is not None else 1),
        slower_only=scenario(max(1, train_ratio), max(1, drain_ratio or 1)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed", type=Path, help="1+2 aggregate from the native trace and Iris receipts")
    parser.add_argument("replay", type=Path, help="tool_replay output for the same step")
    parser.add_argument("target", type=Path, help="rendered 1+9 launch YAML")
    parser.add_argument("--coordinator-seconds", type=int, required=True)
    parser.add_argument("--before-workers", type=float, required=True, help="coordinator seconds before GPU startup")
    parser.add_argument("--startup-extra", type=float, default=0)
    parser.add_argument("--cold-seconds", type=float, required=True)
    args = parser.parse_args()
    observed = json.loads(args.observed.read_bytes())
    replay = json.loads(args.replay.read_bytes())
    target = yaml.safe_load(args.target.read_bytes())
    assert target["iris"]["allocation"]["num_nodes"] == 160 and target["iris"]["priority"] == "production"
    trainer = target["skyrl"]["trainer"]
    buf = trainer["rollout_buffer"]
    runner = target["skyrl"]["trajectory_runner"]
    assert trainer["train_batch_size"] == 128 and trainer["max_steps"] == replay["forecast_updates"]
    assert buf["groups_per_family"] == {k: 4 * v for k, v in observed["settings"]["quota"].items()}
    assert (buf["refill"], buf["dispatch_batches"], buf["max_staleness_steps"]) == ("completion", 8, replay["limit"])
    assert (runner["rollout_workers"]["num_workers"], runner["max_concurrent_training_machine_tasks"]) == (32, 224)
    output = budget(
        observed,
        replay,
        gpu_s=target["iris"]["timeout"],
        coordinator_s=args.coordinator_seconds,
        queue_s=args.before_workers,
        startup_extra_s=args.startup_extra,
        cold_s=args.cold_seconds,
    )
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
