# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Estimate family progress in completed 25-update T or F runs from generated groups."""

from collections import defaultdict
from dataclasses import dataclass
from statistics import mean

import click
import numpy as np
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE
from finestore.rl.run_records import read_attempts, run_records_root

from experiments.post_training.hierarchy163.data import SEED, sampling_family
from experiments.post_training.mismatch_probe.metrics import prompt_cluster_bootstrap

GROUP_SIZE = 4
UPDATES = 25
WINDOW = 8


@dataclass(frozen=True)
class Observation:
    task_id: str
    step: int
    reward: float


def family_groups(exports: str) -> dict[str, list[Observation]]:
    """Count complete first-attempt groups by policy version, including asynchronous surplus."""
    (attempt,) = read_attempts(exports)
    view = ReadView(run_records_root(exports))
    records = view.iter_rows(
        ROLLOUT_ATTEMPTS_TABLE,
        columns=["task_id", "group_id", "policy_step", "outcome", "retry_index", "repetition_index"],
        where=[("attempt_id", "==", attempt), ("phase", "==", "train")],
    )
    groups = defaultdict(dict)
    for row in records:
        if row["retry_index"] or not 1 <= row["policy_step"] <= UPDATES:
            continue
        key = row["task_id"], row["policy_step"], row["group_id"]
        reward = row["outcome"]["reward"]
        if reward not in (0, 1) or row["repetition_index"] in groups[key]:
            raise ValueError(f"Unexpected reward or duplicate sample in {key}")
        groups[key][row["repetition_index"]] = reward

    by_family = defaultdict(list)
    for (task_id, step, _), scores in sorted(groups.items()):
        if len(scores) != GROUP_SIZE:
            continue
        family = sampling_family(task_id, "T")
        by_family[family].append(Observation(task_id, step, mean(scores.values())))
    return dict(by_family)


def summarize_progress(observations: list[Observation]) -> str:
    """Compare disjoint early and late windows with prompt-clustered uncertainty."""
    steps = np.array([obs.step for obs in observations])
    rewards = np.array([obs.reward for obs in observations])
    early = steps <= WINDOW
    late = steps > UPDATES - WINDOW
    mixed = (rewards > 0) & (rewards < 1)
    if not early.any() or not late.any():
        return f"insufficient coverage ({early.sum()} early, {late.sum()} late)"

    def changes(indices: list[int]) -> dict[str, float]:
        sample = rewards[indices]
        a, b = sample[early[indices]], sample[late[indices]]
        return {"gain": 100 * (float(b.mean()) - float(a.mean())) if len(a) and len(b) else float("nan")}

    boot = prompt_cluster_bootstrap([obs.task_id for obs in observations], changes, seed=SEED, draws=5000)
    lo, hi = boot.intervals["gain"]
    return (
        f"groups={len(steps)} unique={len({obs.task_id for obs in observations})} "
        f"early={rewards[early].mean():.1%} ({early.sum()}) late={rewards[late].mean():.1%} ({late.sum()}) "
        f"gain={boot.point['gain']:+.1f} pp [{lo:.1f}, {hi:.1f}] "
        f"mixed={mixed.mean():.1%} late_mixed={mixed[late].mean():.1%}"
    )


@click.command()
@click.argument("exports")
def main(exports: str) -> None:
    for family, observations in sorted(family_groups(exports).items()):
        click.echo(f"{family} {summarize_progress(observations)}")


if __name__ == "__main__":
    main()
