# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-duration event replay. Durations include historical pauses. Speeds are scenario inputs."""

import argparse
import collections
import heapq
import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path

SINGLE = dict(if_calendar=6, ifeval=6, polaris=9, reasoning_gym=6, stem_mcqa_rima=5)
MIXED = dict(calibforge=7, if_calendar=5, ifeval=5, polaris=7, reasoning_gym=5, stem_mcqa_rima=3)
SAMPLES = 8
WINDOW = 8


@dataclass
class Group:
    family: str
    lease: int
    target: int
    responses: list
    retry: bool
    remaining: int = SAMPLES
    worker: int = 0


def simulate(bank, *, scale, mix, rule, age, train, seed, updates, factor, machine_slots=None, drain_at=(), workers=1):
    """Use the same per-family stream in every arm. Only a published batch frees its outstanding quota."""
    rng = {f: random.Random(f"{seed}-{f}") for f in mix}
    slots = {f: n * scale for f, n in mix.items()}
    size = sum(slots.values())
    capacity = size * 4 * SAMPLES
    pool = capacity // SAMPLES * (factor if rule == "prefetch" else 1)
    order = collections.deque(slots)
    outstanding = collections.Counter()
    full = rule == "full"
    batches = collections.defaultdict(list)
    counts = collections.defaultdict(collections.Counter)
    retries = collections.defaultdict(collections.deque)
    fifo = collections.deque()
    events = []
    ids = itertools.count()
    step = 1
    now = 0.0
    busy = False
    delivered = leased = trained = stale = dropped = attempts = retried = waiting = 0
    active = running = 0
    idle = collections.Counter()
    by_age = collections.Counter()
    grade_time = 0.0
    peak_outstanding = 0
    history = []
    drains = {}
    draining = False
    if drain_at:
        assert rule == "completion" and all(0 < i <= updates for i in drain_at)
    if machine_slots is not None:
        assert machine_slots > 0 and "calibforge" in mix
    assert workers > 0
    if workers > 1:
        assert rule == "completion" and machine_slots and machine_slots % workers == 0
    available = [[0.0] * ((machine_slots or 0) // workers) for _ in range(workers)]
    pending = [0] * workers
    tool_count = 0
    queued_seconds = 0.0

    def refill():
        nonlocal active, running, leased, retried, peak_outstanding, grade_time, attempts
        nonlocal tool_count, queued_seconds
        while (active + len(fifo) + SAMPLES <= capacity) if rule == "completion" else (running < pool):
            first = min(outstanding[f] // slots[f] for f in order)
            if first == WINDOW:
                break
            family = next(f for f in order if outstanding[f] // slots[f] == first)
            order.rotate(-order.index(family) - 1)
            retry = bool(retries[family])
            if retry:
                responses = retries[family].popleft()
                retried += 1
            else:
                responses = rng[family].choice(bank[family])
            # The runner dispatches an entire group to one worker. It balances pending groups
            # across all families. Only machine tasks contend for that worker's sandbox slots.
            worker = min(range(workers), key=pending.__getitem__) if workers > 1 else 0
            pending[worker] += 1
            group = Group(family, step, step + first, responses, retry, worker=worker)
            outstanding[family] += 1
            running += 1
            leased += 1
            fifo.extend((group, r) for r in responses)
        peak_outstanding = max(peak_outstanding, outstanding.total())
        while fifo and active < capacity:
            group, (_, duration, grade) = fifo.popleft()
            start = now
            if group.family == "calibforge":
                tool_count += 1
                if slots_here := available[group.worker]:
                    # Keep the response slot while waiting for a machine.
                    start = max(now, heapq.heappop(slots_here))
                    heapq.heappush(slots_here, start + duration)
                    queued_seconds += start - now
            heapq.heappush(events, (start + duration, next(ids), group, grade))
            active += 1
            attempts += 1
            grade_time += grade

    refill()
    while step <= updates or draining:
        end, _, group, _ = heapq.heappop(events)
        elapsed = end - now
        if not busy and not draining:
            waiting += elapsed
        if active < capacity:
            reason = "window" if outstanding.total() == WINDOW * size else "credits" if rule == "completion" else "tail"
            idle["drain" if draining else reason] += (capacity - active) * elapsed
        now = end
        if group is None:
            assert busy and counts[step] == slots
            outstanding.subtract(counts.pop(step))
            batch = batches.pop(step)
            for accepted in batch:
                tokens = sum(r[0] for r in accepted.responses)
                by_age[step - accepted.lease] += tokens
                trained += tokens
            history.append((now, waiting, trained, dropped))
            step += 1
            busy = False
            if step - 1 in drain_at:
                draining = True
                drains[step - 1] = dict(active=active, groups=running)
            elif step > updates:
                break
        else:
            active -= 1
            group.remaining -= 1
            if not group.remaining:
                pending[group.worker] -= 1
                running -= 1
                delivered += 1
                target = group.target if full else step + int(busy)
                f = group.family
                if not full:
                    while counts[target][f] == slots[f]:
                        target += 1
                if target - group.lease > age:
                    assert not full
                    stale += 1
                    dropped += sum(r[0] for r in group.responses)
                    outstanding[f] -= 1
                    if not group.retry:
                        retries[f].append(group.responses)
                else:
                    assert target >= step + int(busy) and counts[target][f] < slots[f]
                    batches[target].append(group)
                    counts[target][f] += 1
        if draining:
            # Requests already queued for a machine keep their rollout slots. Stop new leases.
            if active:
                continue
            assert not events and not fifo and not running
            drains[step - 1]["seconds"] = now - history[-1][0]
            if step > updates:
                break
            draining = False
        if not busy and len(batches[step]) == size:
            busy = True
            heapq.heappush(events, (now + train, next(ids), None, 0))
        if group is None or group.remaining == 0 or rule in ("completion", "prefetch"):
            refill()
    assert leased == updates * size + outstanding.total() + stale and delivered == leased - running
    assert sum(pending) == running and min(pending) >= 0
    assert max(by_age) <= age and peak_outstanding <= WINDOW * size
    assert attempts == SAMPLES * leased - len(fifo) and 0 <= active <= capacity
    grade_time -= sum(min(end - now, grade) for end, _, _, grade in events)
    start, initial_wait, first_tokens, _ = history[0]
    return dict(
        layout=3 if scale == 1 else 10,
        families=len(mix),
        rule=rule,
        age=age,
        seed=seed,
        train=train,
        updates=updates,
        factor=factor if rule == "prefetch" else 1,
        max_active=capacity,
        first_wait=initial_wait,
        warm_wait=(waiting - initial_wait) / (now - start),
        warm_tokens_per_second=(trained - first_tokens) / (now - start),
        idle=idle.total() / (capacity * now),
        causes={k: v / (capacity * now) for k, v in idle.items()},
        grading_per_slot=grade_time / (capacity * now),
        high_water=peak_outstanding,
        leased=leased,
        active=active,
        queued=len(fifo),
        pending=outstanding.total(),
        stale=stale,
        retries=retried,
        dropped=dropped,
        tokens=trained,
        lease_age=by_age,
        machine_slots=machine_slots,
        tool_requests=tool_count,
        assigned_queue_seconds=queued_seconds,
        history=history,
        **(dict(workers=workers) if workers > 1 else {}),
        **(dict(drains=drains, elapsed_with_drains=now) if drain_at else {}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--learner", type=float, nargs=2, default=(20.0, 65.0))
    parser.add_argument("--mix", choices=["single", "mixed"], required=True)
    parser.add_argument("--machine-slots", type=int, help="Model CalibForge concurrency as a shared FIFO pool.")
    parser.add_argument("--workers", type=int, default=1, help="Partition machine slots across least-loaded workers.")
    parser.add_argument("--drain-at", type=int, nargs="+", help="Pause completion refill after these updates.")
    args = parser.parse_args()
    rules = ["completion"] if args.drain_at or args.workers > 1 else ["full", "group", "prefetch", "completion"]
    mix = SINGLE if args.mix == "single" else MIXED
    for scale, tag, seconds in zip([1, 4], ["b128", "t19b"], args.learner, strict=True):
        bank = collections.defaultdict(list)
        for file in [tag, "tools"] if args.mix == "mixed" else [tag]:
            for family, trials in json.loads((args.trace_dir / f"{file}.times").read_text()):
                assert len(trials) == SAMPLES
                if family in mix:
                    bank[family].append(trials)
        assert set(bank) == set(mix)
        for seed, age, speed, rule in itertools.product(range(args.seeds), [8, 16, 32], [0.5, 1, 2], rules):
            row = simulate(
                bank,
                scale=scale,
                mix=mix,
                age=age,
                rule=rule,
                train=seconds * speed,
                seed=20261020 + seed,
                updates=args.updates,
                factor=2,
                machine_slots=args.machine_slots,
                drain_at=args.drain_at or (),
                workers=args.workers,
            )
            print(json.dumps(row, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
