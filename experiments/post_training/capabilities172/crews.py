# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Practice applying a resource limit to small projects, with and without a shared crew."""

import random
from dataclasses import replace
from enum import StrEnum
from string import ascii_uppercase

from experiments.post_training.capabilities172 import scheduling
from experiments.post_training.capabilities172.core_tasks import CoreCase


class Staffing(StrEnum):
    SHARED = "One crew serves each trade. Tasks of the same trade cannot overlap."
    SEPARATE = "Each task has its own crew. Tasks of the same trade may overlap."


type Project = tuple[tuple[scheduling.Job, ...], tuple[scheduling.Window, ...]]

_TRADES = ("plumbing", "wiring")
_PROJECTS = ((3, 1), (4, 1), (4, 2), (5, 2))


def _project(seed: int, index: int, size: int, trades: int, staffing: Staffing, seen: set[Project]) -> CoreCase:
    rng = random.Random(f"ih172-crew-v1:{seed}:{size}:{trades}:{index}")
    for _ in range(128):
        jobs = scheduling._draw(rng, size, trades)
        if len({job.station for job in jobs}) != trades:
            continue
        breaks = tuple((t, t + rng.randint(1, 4)) for t in rng.choices(range(2, 10), k=trades))
        if (jobs, breaks) not in seen:
            seen.add((jobs, breaks))
            break
    else:
        raise ValueError("Could not draw a new project with every trade represented")
    lines = [
        "Work may start at minute zero. Use whole minutes. " + staffing.value,
        "Different trades may work at the same time. Each task needs one crew for its full duration, without "
        "interruption. All crews of a trade must stop during its break. Finishing when a break begins and "
        "starting when a break ends are allowed. A task can start the instant all its prerequisites finish.",
    ]
    for trade, (first, last) in enumerate(breaks):
        lines.append(f"Break for {_TRADES[trade]} runs from minute {first} to minute {last}.")
    for label, job in zip(ascii_uppercase[:size], jobs, strict=True):
        parents = " and ".join(ascii_uppercase[p] for p in job.predecessors) or "none"
        lines.append(f"{label} needs {_TRADES[job.station]} for {job.duration} min. Prerequisites are {parents}.")
    lines.append("At what minute can the entire project first be complete?")
    shared = scheduling.finish_time(jobs, breaks)
    separate = scheduling.finish_time(
        tuple(replace(j, station=i) for i, j in enumerate(jobs)), tuple(breaks[j.station] for j in jobs)
    )
    expected, alternative = (shared, separate) if staffing == Staffing.SHARED else (separate, shared)
    return CoreCase(
        case_id=f"crew-{seed}-{size}-{trades}-{index:04d}-{staffing.name.lower()}",
        domain=f"crew_{staffing.name.lower()}",
        level=size - 2,
        question="\n".join(lines),
        expected=str(expected),
        distractor=str(alternative if alternative != expected else expected - 1),
    )


def block(seed: int, number: int, separate_per_cell: int, seen: set[Project]) -> list[CoreCase]:
    """Keep the tasks fixed and change the rule on a balanced subset in each block."""
    result = []
    for size, trades in _PROJECTS:
        rng = random.Random(f"ih172-crews-v1:{seed}:{number}:{size}:{trades}")
        separate = rng.sample(range(16), separate_per_cell)
        for j in range(16):
            staffing = Staffing.SEPARATE if j in separate else Staffing.SHARED
            result.append(_project(seed, number * 16 + j, size, trades, staffing, seen))
    return result
