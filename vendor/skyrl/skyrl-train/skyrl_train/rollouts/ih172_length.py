"""The Snowball stopping study's constrained updates on labelled training groups."""

import math
from statistics import median

from skyrl_train.rollouts.ih172_modes import MODE, valid_boundary
from skyrl_train.trajectory_runners.trajectory_reward_shaping import (
    NormalizedReward,
    refresh_trajectory_reward_shaping_metrics,
)
from skyrl_train.trajectory_runners.types import TaskRequestBatch, TrajectoryBatch

BUDGET_LABEL = "ih172_median_generated"
SOLVED_LABEL = "ih172_shortest_clean"
MEDIAN_LABEL = "ih172_group_median_clean"
TAIL_LABEL = "ih172_longer_clean"
DRAWS = 4
MAX_COST = 0.25
TAIL_FLOOR = 256


def apply_length_budget(request: TaskRequestBatch, batch: TrajectoryBatch) -> None:
    """Apply the selected training cost after verifier and boundary checks."""
    metadata = request.batch_metadata
    if metadata is None or metadata.training_phase != "train":
        return
    keys = (BUDGET_LABEL, SOLVED_LABEL, MEDIAN_LABEL, TAIL_LABEL)
    labels = [tuple(row.spec.task.labels.get(key) for key in keys) for row in request.rows]
    if all(value is None for values in labels for value in values):
        return
    if metadata.global_step is None or metadata.global_step < 1:
        raise ValueError("Expected a one-based training step")
    if len({row.spec.task.id for row in request.rows}) != 1 or len(set(labels)) != 1:
        raise ValueError("Length shaping requires a single prompt group with a shared rule")
    frozen, shortest, middle, tail = labels[0]
    if sum(value is not None for value in labels[0]) != 1 or (frozen is None and "1" not in (shortest, middle, tail)):
        raise ValueError("Expected exactly one recognized length rule")
    if frozen is not None and metadata.global_step % 2 == 0:
        return
    outcomes = batch.get("unshaped_rewards")
    parts = batch.get("reward_shaping_components")
    stops = batch.get("stop_reasons")
    if outcomes is None or parts is None or stops is None:
        raise ValueError("Missing verifier outcomes, shaping components or stop reasons")
    if len(request.rows) != DRAWS or len(outcomes) != DRAWS or len(batch["response_ids"]) != DRAWS:
        raise ValueError("Expected four single-turn responses")
    if any(batch.get("exclude_from_baseline") or []):
        return
    modes = {row.spec.task.labels.get(MODE, "algebra") for row in request.rows}
    if len(modes) != 1 or ("gsm" in modes and shortest is None):
        raise ValueError("Expected one mode and a shortest-reply rule for direct answers")
    mode = modes.pop()
    lengths = []
    for i, ids in enumerate(batch["response_ids"]):
        if parts[i]["successful_length"] != 0:
            raise ValueError("Cannot combine length costs")
        tokens = list(ids)
        eligible = (
            (outcomes[i] == 1 if frozen is None else outcomes[i] > 0)
            and stops[i] == "stop"
            and parts[i]["reasoning_span"] == 0
            and valid_boundary(mode, tokens)
        )
        lengths.append(len(tokens) if eligible else 0)

    if tail is not None:
        # Zero denotes an ineligible reply. Only a clean success can anchor another reply.
        reference = max(TAIL_FLOOR, min(filter(None, lengths), default=0))
        costs = [MAX_COST * (1.0 - reference / n) if n > reference else 0.0 for n in lengths]
    elif frozen is None:
        if not all(lengths):
            return
        reference = median(lengths) if middle is not None else min(lengths)
        costs = [MAX_COST * max(0.0, 1.0 - reference / n) for n in lengths]
    else:
        budget = float(frozen)
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("Expected a finite positive length budget")
        scale = MAX_COST * sum(score > 0 for score in outcomes) / DRAWS
        costs = [scale * min(1.0, max(0.0, n / budget - 1.0)) for n in lengths]

    for i, cost in enumerate(costs):
        if not cost:
            continue
        parts[i]["successful_length"] = -cost
        reward = NormalizedReward.from_output(batch["rewards"][i])
        batch["rewards"][i] = reward.with_penalty(batch["loss_masks"][i], -cost)
    refresh_trajectory_reward_shaping_metrics(batch)
