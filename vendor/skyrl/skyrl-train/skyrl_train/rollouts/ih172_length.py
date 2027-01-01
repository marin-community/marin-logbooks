"""The Snowball stopping study's constrained updates on labelled algebra training groups."""

import math

from skyrl_train.trajectory_runners.trajectory_reward_shaping import (
    NormalizedReward,
    refresh_trajectory_reward_shaping_metrics,
)
from skyrl_train.trajectory_runners.types import TaskRequestBatch, TrajectoryBatch

BUDGET_LABEL = "ih172_median_generated"
DRAWS = 4
START_THINK = 128002
END_THINK = 128003
MAX_COST = 0.25


def apply_length_budget(request: TaskRequestBatch, batch: TrajectoryBatch) -> None:
    """Charge excess generated tokens on clean successes only during odd training steps."""
    metadata = request.batch_metadata
    if metadata is None or metadata.training_phase != "train":
        return
    labels = [row.spec.task.labels.get(BUDGET_LABEL) for row in request.rows]
    if not any(value is not None for value in labels):
        return
    if metadata.global_step is None or metadata.global_step < 1:
        raise ValueError("Expected a one-based training step")
    if metadata.global_step % 2 == 0:
        return
    if len({row.spec.task.id for row in request.rows}) != 1 or len(set(labels)) != 1 or labels[0] is None:
        raise ValueError("Length shaping requires a single prompt group with a shared budget")
    budget = float(labels[0])
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("Expected a finite positive length budget")
    outcomes = batch.get("unshaped_rewards")
    parts = batch.get("reward_shaping_components")
    stops = batch.get("stop_reasons")
    if outcomes is None or parts is None or stops is None:
        raise ValueError("Missing verifier outcomes, shaping components or stop reasons")
    if len(request.rows) != DRAWS or len(outcomes) != DRAWS or len(batch["response_ids"]) != DRAWS:
        raise ValueError("Expected four single-turn responses")
    if any(batch.get("exclude_from_baseline") or []):
        return
    scale = MAX_COST * sum(score > 0 for score in outcomes) / DRAWS
    for i, ids in enumerate(batch["response_ids"]):
        if parts[i]["successful_length"] != 0:
            raise ValueError("Cannot combine a frozen question budget with a constant length charge")
        if outcomes[i] <= 0 or stops[i] != "stop" or parts[i]["reasoning_span"] != 0:
            continue
        tokens = list(ids)
        if tokens[:1] != [START_THINK] or tokens.count(START_THINK) != 1 or tokens.count(END_THINK) != 1:
            continue
        if tokens.index(END_THINK) <= 1 or len(tokens) <= budget:
            continue
        cost = scale * min(1.0, len(tokens) / budget - 1.0)
        parts[i]["successful_length"] = -cost
        reward = NormalizedReward.from_output(batch["rewards"][i])
        batch["rewards"][i] = reward.with_penalty(batch["loss_masks"][i], -cost)
    refresh_trajectory_reward_shaping_metrics(batch)
