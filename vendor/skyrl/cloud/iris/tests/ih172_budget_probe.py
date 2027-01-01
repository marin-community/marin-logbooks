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


def probe(phase, step, task, case="original"):
    spec = TaskRolloutSpec(
        task=TaskSpec.model_validate(task),
        harness="single_turn",
        task_machine=None,
        verifier_machine=None,
        limits=RolloutLimits(
            max_turns=1,
            max_total_tokens=1024,
            model_turn_timeout=None,
            tool_turn_timeout=None,
            total_turn_timeout=None,
            attempt_timeout=None,
            verifier_timeout=None,
            cleanup_timeout=10,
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
    if case != "original":
        output["rewards"] = [1.0] * 4
        output["reasoning_span_violations"] = [0] * 4
        output["reasoning_span_violation_tokens"] = [[] for _ in responses]
        if case == "failed":
            output["rewards"][2] = 0.0
        elif case == "cutoff":
            output["stop_reasons"][2] = "length"
        elif case == "nested":
            marker = data.get("extra_marker", responses[3][0])
            output["response_ids"] = [*responses[:3], [marker, *responses[3]]]
            output["loss_masks"][3].append(1)
    batch = finalize_trajectory_batch(request, output, data["generator"])
    return {
        "raw": batch["unshaped_rewards"],
        "shaped": batch["rewards"],
        "incidence": batch["rollout_metrics"]["generate/reward_shaping/successful_length_incidence"],
    }


if "solved" in data:
    results = {case: probe("train", 2, data["solved"], case) for case in ("clean", "failed", "cutoff", "nested")}
    results["odd"] = probe("train", 1, data["solved"], "clean")
    results["eval"] = probe("eval", 2, data["solved"], "clean")
    print(json.dumps(results))
    sys.exit(0)

print(
    json.dumps(
        {
            "constrained": probe("train", 1, data["task"]),
            "free": probe("train", 2, data["task"]),
            "monitor": probe("eval", 1, data["task"]),
            "unlabelled": probe("train", 1, data["unlabelled"]),
        }
    )
)
