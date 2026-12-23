# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unseen production schedules with dependencies and station downtime."""

import itertools
import random
from dataclasses import dataclass
from functools import cache
from typing import Literal

from experiments.post_training.capabilities172.applied import Case

_LABELS = "ABCDEFG"
_PER_LEVEL = 48
# Job count and station count. All jobs are non-preemptive.
_LEVELS = ((6, 1), (6, 2), (7, 2))


@dataclass(frozen=True)
class Job:
    duration: int
    station: int
    predecessors: tuple[int, ...]


Window = tuple[int, int]


def finish_time(jobs: tuple[Job, ...], downtime: tuple[Window, ...]) -> int:
    """Enumerate feasible job orders, starting each job as soon as its order allows."""

    def visit(ends: tuple[int, ...], free: tuple[int, ...]) -> None:
        nonlocal best
        if all(ends):
            best = min(best, max(free))
            return
        for i, job in enumerate(jobs):
            if ends[i] or any(not ends[j] for j in job.predecessors):
                continue
            t = max(free[job.station], max((ends[j] for j in job.predecessors), default=0))
            start, end = downtime[job.station]
            if t < end and t + job.duration > start:
                t = end
            finish = t + job.duration
            if finish >= best:
                continue
            station = job.station
            visit((*ends[:i], finish, *ends[i + 1 :]), (*free[:station], finish, *free[station + 1 :]))

    # A serial schedule after all downtime is feasible for every generated DAG.
    best = max(end for _, end in downtime) + sum(j.duration for j in jobs)
    visit((0,) * len(jobs), (0,) * len(downtime))
    return best


def _topology(jobs: tuple[Job, ...]) -> tuple:
    """Identify equivalent dependency orders under relabeling and redundant edges."""

    @cache
    def ancestors(i: int) -> frozenset[int]:
        parents = jobs[i].predecessors
        return frozenset(parents).union(*(ancestors(j) for j in parents))

    n = len(jobs)
    degrees = [(len(ancestors(i)), sum(i in ancestors(j) for j in range(n))) for i in range(n)]
    groups = [[i for i, d in enumerate(degrees) if d == degree] for degree in sorted(set(degrees))]
    # Isomorphisms can permute nodes only within a shared in/out-degree group.
    keys = []
    for parts in itertools.product(*(itertools.permutations(group) for group in groups)):
        order = tuple(itertools.chain.from_iterable(parts))
        keys.append(tuple(sum(1 << k for k, j in enumerate(order) if j in ancestors(i)) for i in order))
    return min(keys)


def _render(jobs: tuple[Job, ...], downtime: tuple[Window, ...]) -> str:
    lines = [
        "Schedule every job, beginning no earlier than time 0. All times are whole hours. "
        "Each job runs without interruption on its assigned station. Each station can run one job at a time. "
        "Stations can run in parallel. Wait for all listed predecessors to finish before starting a job. "
        "A job must finish by the start of its station's downtime or begin at or after the end of that downtime. "
        "A job can start at the instant another finishes.",
    ]
    for i, (start, end) in enumerate(downtime, 1):
        lines.append(f"Station {i} has downtime from time {start} to time {end}.")
    for i, job in enumerate(jobs):
        dependencies = ", ".join(_LABELS[j] for j in job.predecessors) or "none"
        lines.append(
            f"Job {_LABELS[i]} takes {job.duration} h on station {job.station+1}. Predecessors are {dependencies}."
        )
    lines.append("What is the earliest time by which all jobs can be finished?")
    return "\n".join(lines)


def _draw(rng: random.Random, n: int, stations: int) -> tuple[Job, ...]:
    order = rng.sample(range(n), n)
    return tuple(
        Job(length, rng.randrange(stations), tuple(j for j in range(n) if order[j] < order[i] and rng.random() < 0.34))
        for i, length in enumerate(rng.sample(range(1, 10), n))
    )


def cases(split: Literal["dev", "heldout"]) -> list[Case]:
    """Use fresh dependency orders for the second split, without screening answers."""
    if split not in ("dev", "heldout"):
        raise ValueError(split)
    result = []
    seen = set()
    for level, (n, stations) in enumerate(_LEVELS, 1):
        rng = random.Random(f"ih172-schedule-v1:{level}")
        count = 0
        for _ in range(20000):
            jobs = _draw(rng, n, stations)
            if len({job.station for job in jobs}) != stations:
                continue
            topology = _topology(jobs)
            if topology in seen:
                continue
            seen.add(topology)
            count += 1
            current = "dev" if count <= _PER_LEVEL else "heldout"
            windows = tuple((start, start + rng.randint(2, 5)) for start in rng.choices(range(2, 11), k=stations))
            if current == split:
                key = f"schedule-{split}-{level}-{(count-1) % _PER_LEVEL:02d}"
                result.append(
                    Case(key, f"station_{stations}_jobs_{n}", level, _render(jobs, windows), finish_time(jobs, windows))
                )
            if count == 2 * _PER_LEVEL:
                break
        else:
            raise ValueError(f"Could not fill level {level}")
    return result
