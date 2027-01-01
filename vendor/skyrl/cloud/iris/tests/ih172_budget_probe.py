"""Exercise the study's full batch finalizer in the native SkyRL environment."""

import json
import sys
from pathlib import Path

from cloud.iris import launch_config
from cloud.iris.config_cli import verify_checkout
from rolloutengine.models import RolloutLimits, TaskRolloutSpec
from skyrl_train.rollouts.finalization import finalize_trajectory_batch
from skyrl_train.task_inputs import TaskInput, TrajectoryMetadata
from skyrl_train.trajectory_runners.types import BatchMetadata, TaskRequestBatch
from taskcompendium.models import TaskSpec

verify_checkout(Path(sys.argv[1]), launch_config)
data = json.loads(Path(sys.argv[2]).read_text())


def probe(phase, step, task):
    spec = TaskRolloutSpec(
        task=TaskSpec.model_validate(task),
        harness="single_turn",
        task_machine=None,
        verifier_machine=None,
        limits=RolloutLimits(
            max_turns=1, max_total_tokens=1024, model_turn_timeout=None, tool_turn_timeout=None,
            total_turn_timeout=None, attempt_timeout=None, verifier_timeout=None, cleanup_timeout=10,
        ),
    )
    row = TaskInput(spec, TrajectoryMetadata(uid="budget", metric_class="algebra"))
    request = TaskRequestBatch(rows=(row,) * 4, batch_metadata=BatchMetadata(step, phase))
    responses = data["ids"]
    output = {
        "prompt_token_ids": [[1]] * 4,
        "response_ids": responses,
        "rewards": [1.0, 1.0, 0.0, 1.0],
        "loss_masks": [[1] * len(ids) for ids in responses],
        "verification_results": [None] * 4,
        "evidence_messages": [[{"role": "assistant", "content": "done"}]] * 4,
        "stop_reasons": ["stop"] * 4,
        "error_treatments": [None] * 4,
        "exception_types": [None] * 4,
        "server_errors": [None] * 4,
        "rollout_metrics": {},
        "reasoning_span_violations": [0, 0, 0, 1],
        "reasoning_span_violation_tokens": [[], [], [], [1]],
    }
    batch = finalize_trajectory_batch(request, output, data["generator"])
    return {
        "raw": batch["unshaped_rewards"],
        "shaped": batch["rewards"],
        "incidence": batch["rollout_metrics"]["generate/reward_shaping/successful_length_incidence"],
    }


print(json.dumps({
    "constrained": probe("train", 1, data["task"]),
    "free": probe("train", 2, data["task"]),
    "monitor": probe("eval", 1, data["task"]),
    "unlabelled": probe("train", 1, data["unlabelled"]),
}))
