"""Probe Snowball stopping modes at the native training runtime's engine boundary."""

import asyncio
import json
import sys
from pathlib import Path

from cloud.iris import launch_config
from cloud.iris.config_cli import verify_checkout
from rolloutengine.models import ModelRequest, RolloutLimits, TaskRolloutSpec
from skyrl_train.rollouts.finalization import finalize_trajectory_batch
from skyrl_train.rollouts.ih172_modes import mode_template
from skyrl_train.rollouts.task_worker import _model_turn
from skyrl_train.task_inputs import TaskInput, TrajectoryMetadata, task_messages
from skyrl_train.trajectory_runners.model_clients import DirectModelClient, EXACT_PROMPT_TOKEN_IDS_KEY
from skyrl_train.trajectory_runners.types import BatchMetadata, TaskRequestBatch
from taskcompendium.grading import grade_answer
from taskcompendium.models import ConversationTrace, GradingAttempt, TaskSpec, TextMessage
from transformers import AutoTokenizer

verify_checkout(Path(sys.argv[1]), launch_config)
data = json.loads(Path(sys.argv[2]).read_text())


def row_for(task):
    spec = TaskRolloutSpec(
        task=TaskSpec.model_validate(task),
        harness="single_turn",
        task_machine=None,
        verifier_machine=None,
        limits=RolloutLimits(
            max_turns=1,
            max_total_tokens=4096,
            model_turn_timeout=None,
            tool_turn_timeout=None,
            total_turn_timeout=None,
            attempt_timeout=None,
            verifier_timeout=None,
            cleanup_timeout=10,
        ),
    )
    return TaskInput(spec, TrajectoryMetadata(uid=spec.task.id, metric_class=spec.task.source.dataset))


def score(task, answer):
    trace = ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=answer)))
    return grade_answer(task, GradingAttempt(conversation=trace, stop_reason="stop")).reward


class LocalTransport:
    """Check both tokenization and completion options with the pinned tokenizer."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    async def tokenize(self, request):
        body = request["json"]
        ids = self.tokenizer.apply_chat_template(
            body["messages"], add_generation_prompt=body["add_generation_prompt"],
            tokenize=True, return_dict=False, **body["chat_template_kwargs"],
        )
        return {"tokens": ids}

    async def chat_completion(self, request):
        body = request["json"]
        assert body[EXACT_PROMPT_TOKEN_IDS_KEY] == self.expected
        assert body["chat_template_kwargs"] == self.options
        return {"choices": [{"token_ids": [self.tokenizer.eos_token_id], "finish_reason": "stop",
                             "message": {"role": "assistant", "content": ""}}]}


async def preflight():
    engine = LocalTransport(AutoTokenizer.from_pretrained(data["tokenizer"], local_files_only=True))
    client = DirectModelClient(engine)
    lengths = []
    for example in data["examples"]:
        spec = row_for(example["task"]).spec
        engine.expected = example["tokens"]
        engine.options = example["options"]
        turn = await _model_turn(
            client, ModelRequest(messages=tuple(task_messages(spec)), options={}),
            sampling_params={"max_tokens": 4096}, max_context_length=32768,
            max_prompt_length=data["limit"], chat_template_kwargs=mode_template(spec.task, data["template"]),
            session_id=spec.task.id,
        )
        assert list(turn.prompt_token_ids) == engine.expected
        assert score(spec.task, example["answer"]) == 1
        lengths.append(len(turn.prompt_token_ids))
    return {"matched": len(lengths), "max_prompt": max(lengths)}


def probe():
    rows = tuple(row_for(task) for task in data["tasks"])
    request = TaskRequestBatch(rows=rows, batch_metadata=BatchMetadata(1, "train"))
    responses = data["ids"]
    count = len(rows)
    output = {
        "prompt_token_ids": [[1]] * count,
        "response_ids": responses,
        "rewards": [score(row.spec.task, answer) for row, answer in zip(rows, data["answers"], strict=True)],
        "loss_masks": [[1] * len(ids) for ids in responses],
        "verification_results": [None] * count,
        "evidence_messages": [[{"role": "assistant", "content": "done"}]] * count,
        "stop_reasons": ["stop"] * count,
        "error_treatments": [None] * count,
        "exception_types": [None] * count,
        "server_errors": [None] * count,
        "rollout_metrics": {},
        "reasoning_span_violations": [0] * (count - 1) + [1],
        "reasoning_span_violation_tokens": [[] for _ in rows[:-1]] + [[1]],
    }
    batch = finalize_trajectory_batch(request, output, data["generator"])
    return {"raw": batch["unshaped_rewards"], "shaped": batch["rewards"],
            "thinking": [mode_template(row.spec.task, data["template"])["enable_thinking"] for row in rows]}


print(json.dumps(asyncio.run(preflight()) if "examples" in data else probe()))
