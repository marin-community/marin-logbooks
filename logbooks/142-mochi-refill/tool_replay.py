# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Estimate training and drain time from the mixed run's existing task clocks. No payloads or model calls."""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE
from rigging.filesystem.s3_compat import configure_coreweave_s3

from .measure import SAMPLES, audit_events, read
from .replay import MIXED, simulate


def durations(groups, records):
    """Remove measured time outside engine calls from the tool durations before simulating their queues."""
    times = defaultdict(dict)
    for row in records:
        index = (row["group_id"], row["repetition_index"])
        assert row["retry_index"] not in times[index]
        metrics = {m["name"]: m["value"] for m in row["metrics"]}
        times[index][row["retry_index"]] = metrics.get("timing/attempt")

    bank = defaultdict(list)
    stats = Counter()
    for key, g in groups.items():
        if g.commit is None:
            stats["unfinished_" + g.family] += 1
            continue
        responses = []
        assert len(g.timing) == SAMPLES
        for i, (start, end, retries) in enumerate(g.timing):
            observed = duration = end - start
            assert observed > 0
            if g.family == "calibforge":
                chain = times[key, i]
                if set(chain) == set(range(retries + 1)) and all(t is not None and t > 0 for t in chain.values()):
                    inner = sum(chain.values())
                    if inner <= observed + 0.05:
                        duration = min(inner, observed)
                    else:
                        stats["clock_conflicts"] += 1
                else:
                    stats["missing_inner_clock"] += 1
                stats["tool_responses"] += 1
                stats["tool_retries"] += retries
                stats["tool_elapsed_s"] += observed
                stats["tool_service_s"] += duration
            responses.append((g.facts["loss"][i], duration, 0))
        bank[g.family].append(responses)
    return bank, stats


def project(bank, *, age, updates, scale, slots, workers, train, seeds):
    cases = []
    for seed in range(20261020, 20261020 + seeds):
        result = simulate(
            bank,
            scale=scale,
            mix=MIXED,
            rule="completion",
            age=age,
            train=train,
            seed=seed,
            updates=updates,
            factor=1,
            machine_slots=slots,
            workers=workers,
            drain_at=(updates // 2, updates),
        )
        end = result["elapsed_with_drains"]
        middle, final = (result["drains"][n]["seconds"] for n in (updates // 2, updates))
        cases.append(
            dict(
                seed=seed,
                through_four_s=result["history"][3][0],
                through_midpoint_s=result["history"][updates // 2 - 1][0],
                first_drain_s=middle,
                final_drain_s=final,
                training_s=end - middle - final,
                total_s=end,
                stale=result["stale"],
                gb200h_excluding_other_costs=end * (192 if scale == 1 else 640) / 3600,
            )
        )
    return dict(
        workers=workers,
        machine_slots=slots,
        learner_s=train,
        racks=3 if scale == 1 else 10,
        median_s={k: statistics.median(x[k] for x in cases) for k in cases[0] if k.endswith("_s")},
        cases=cases,
    )


def run(directory, through, commit, seeds):
    config = read(directory / "resolved.yaml")["config"]
    trainer = config["skyrl"]["trainer"]
    buf = trainer["rollout_buffer"]
    runner = config["skyrl"]["trajectory_runner"]
    workers = runner["rollout_workers"]["num_workers"]
    slots = runner["max_concurrent_training_machine_tasks"]
    updates = trainer["max_steps"]
    age = buf["max_staleness_steps"]
    assert through in {4, updates // 2, updates}
    assert buf["groups_per_family"] == {k: v * trainer["train_batch_size"] // 32 for k, v in MIXED.items()}
    assert (buf["refill"], buf["dispatch_batches"], workers, slots) == ("completion", 8, 32, 224)
    snapshots = []
    for i in range(1, through + 1):
        snapshots.append(read(directory / "trace" / f"train-{i}.json"))
        if i in (updates // 2, updates):
            snapshots.append(read(directory / "trace" / f"drain-{i}.json"))
    leases, _, _, _ = audit_events(snapshots, buf["groups_per_family"], 8, age)
    attempt = config["run"]["attempt_id"]
    uri = config["artifacts"]["export_root"] + "/run-records"
    view = ReadView.at(uri, commit, cache_bytes=0) if commit else ReadView(uri, cache_bytes=0)
    rows = view.scan(
        ROLLOUT_ATTEMPTS_TABLE,
        columns=["group_id", "repetition_index", "retry_index", "metrics"],
        where=[("attempt_id", "==", attempt), ("phase", "==", "train")],
    ).to_pylist()
    bank, stats = durations(leases, rows)
    assert set(bank) == set(MIXED) and stats["tool_responses"] > 0
    return dict(
        attempt=attempt,
        commit=view.token.commit_id,
        observed_through=through,
        forecast_updates=updates,
        limit=age,
        groups={k: len(v) for k, v in bank.items()},
        stats=stats,
        estimates=[
            project(bank, age=age, updates=updates, scale=s, slots=slots, workers=w, train=t, seeds=seeds)
            for s, t in ((1, 20), (4, 65))
            for w in (1, workers)
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("through", type=int)
    parser.add_argument("--commit")
    parser.add_argument("--seeds", default=7, type=int)
    args = parser.parse_args()
    configure_coreweave_s3()
    print(
        json.dumps(run(args.directory, args.through, args.commit, args.seeds), indent=2, sort_keys=True, allow_nan=False)
    )
