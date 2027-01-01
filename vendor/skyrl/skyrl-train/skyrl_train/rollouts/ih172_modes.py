"""Snowball study only. Enforce the selected mode on single-turn training replies."""

from typing import Any

from skyrl_train.rollouts.ih172_length import END_THINK, START_THINK
from skyrl_train.trajectory_runners.types import TaskRequestBatch, TrajectoryBatch
from taskcompendium.models import TaskSpec

MODE = "ih172_mode"


def mode_template(task: TaskSpec, template: dict[str, Any]) -> dict[str, Any]:
    """Keep mode metadata out of the conversation and shared worker configuration."""
    mode = task.labels.get(MODE)
    if mode is None:
        return template
    if mode not in ("algebra", "gsm"):
        raise ValueError("Unknown Snowball stopping mode")
    return {**template, "enable_thinking": mode == "algebra"}


def valid_boundary(mode: str, ids: list[int]) -> bool:
    if mode == "gsm":
        return START_THINK not in ids and END_THINK not in ids
    if mode != "algebra":
        raise ValueError("Unknown Snowball stopping mode")
    return (
        ids[:1] == [START_THINK]
        and ids.count(START_THINK) == 1
        and ids.count(END_THINK) == 1
        and ids.index(END_THINK) > 1
    )


def mark_mode_violations(request: TaskRequestBatch, batch: TrajectoryBatch) -> None:
    """Add missing violations before the existing once-per-rollout charge."""
    modes = [row.spec.task.labels.get(MODE) for row in request.rows]
    if not any(mode is not None for mode in modes):
        return
    if request.trajectory_ids is not None and list(request.trajectory_ids) != list(batch["trajectory_ids"]):
        raise ValueError("Expected one aligned response per Snowball request")
    counts = batch["reasoning_span_violations"]
    for i, (mode, ids) in enumerate(zip(modes, batch["response_ids"], strict=True)):
        if mode is not None and not counts[i] and not valid_boundary(mode, list(ids)):
            counts[i] = 1
