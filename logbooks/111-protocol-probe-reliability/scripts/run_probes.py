# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the protocol probes against an OpenAI-compatible endpoint that has no server-side tool parser.

The endpoint renders tools with tool_choice="none"; this client parses Hermes `<tool_call>` blocks the way
vLLM's hermes parser does, so the rest of the path (ShellSim machine, fetch provider, exact-match grading)
is the RolloutEngine path that SkyRL's evaluation uses. The answer file is graded in process with verifyit's
ExactSpec defaults, because the runner has no Linux process sandbox for the locked verifier.

usage, from the repository root:
  BASE=<capability-url>/v1 MODEL=<served name> TEMPERATURE=0.7 VARIANTS=16 SAMPLES=16 \
    PYTHONPATH=. uv run python logbooks/111-protocol-probe-reliability/scripts/run_probes.py out.json
"""

import asyncio
import json
import os
import re
import sys
import uuid
from dataclasses import dataclass

import openai
import rolloutengine.engine as rollout_engine_module
from rolloutengine.chat import ChatModel
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.fetch import FetchProvider
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.models import (
    GradedRolloutInterrupted,
    MachineRuntimeSpec,
    ModelRequest,
    ModelTurn,
    RolloutLimits,
    TaskRolloutSpec,
    TraceMode,
)
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import Backend, NetworkPolicy
from taskcompendium.fetch import FETCH_ACTION_INTERFACE
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import AnswerType, CommandSemantics, EnvironmentRequirements

from experiments.post_training.task_curation.datasets.protocol_probes import (
    ANSWER_PATH,
    probe_nonce,
    probe_tasks,
)

_grade_rollout = rollout_engine_module._grade_rollout


async def _grade_file_in_process(spec, messages, outputs, *args, **kwargs):
    # verifyit's ExactSpec defaults (ignore case and whitespace) on the captured answer file; the laptop has no
    # Linux process sandbox to run the locked verifyit grader in.
    if spec.task.answer_type != AnswerType.FILE:
        return await _grade_rollout(spec, messages, outputs, *args, **kwargs)
    body = outputs.get(ANSWER_PATH)
    if body is None or not body.strip():
        return GradeResult(Outcome.GRADED, 0.0, "empty or missing answer file")
    written = "".join(body.decode(errors="replace").split()).lower()
    return GradeResult(Outcome.GRADED, float(written == probe_nonce(spec.task.id)))


rollout_engine_module._grade_rollout = _grade_file_in_process

# Satisfies TaskSpec's "a file answer needs a grading environment" rule; never started, since grading is patched.
UNUSED_GRADER_ENVIRONMENT = EnvironmentRequirements(
    command_semantics=CommandSemantics.LINUX_PROCESS, docker_image="fixture@sha256:" + "0" * 64
)
UNUSED_VERIFIER_BACKEND = "unused-verifier"


class UnusedVerifierFactory(ShellSimMachineFactory):
    def check_environment(self, requirements, spec):
        pass


MAX_NEW_TOKENS = 1024
PROBE_TURNS = 4
REQUEST_WINDOW_TOKENS = 8192
TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.DOTALL)
SHELLSIM_MACHINE = MachineRuntimeSpec(
    backend=Backend.SHELLSIM,
    network=NetworkPolicy.DENY,
    cpus=None,
    memory_mb=None,
    storage_mb=None,
    gpus=0,
    user=None,
    startup_timeout=60,
    cleanup_timeout=60,
)
LIMITS = RolloutLimits(
    max_turns=PROBE_TURNS,
    max_total_tokens=REQUEST_WINDOW_TOKENS,
    model_turn_timeout=600,
    tool_turn_timeout=60,
    total_turn_timeout=None,
    attempt_timeout=1800,
    verifier_timeout=60,
    cleanup_timeout=30,
)


def hermes_parse(text: str) -> tuple[str | None, list[dict] | None]:
    """vLLM hermes parser semantics: content before the first <tool_call>, and the JSON calls; plain text on failure."""
    if "<tool_call>" not in text:
        return text, None
    try:
        calls = []
        for match in TOOL_CALL.findall(text):
            body = json.loads(match[0] or match[1])
            calls.append(
                {
                    "id": f"call-{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": body["name"], "arguments": json.dumps(body.get("arguments", {}))},
                }
            )
    except (json.JSONDecodeError, KeyError, TypeError):
        return text, None
    content = text[: text.find("<tool_call>")]
    return (content if content.strip() else None), calls


@dataclass
class HermesClientModel:
    chat: ChatModel

    async def __call__(self, request: ModelRequest) -> ModelTurn:
        options = dict(request.options)
        if "tools" in options:
            options["tool_choice"] = "none"
        turn = await self.chat(ModelRequest(request.messages, options))
        raw = turn.message["content"]
        content, calls = hermes_parse(raw)
        if calls is None:
            return turn
        message = {"role": "assistant", "content": content or "", "tool_calls": calls}
        return ModelTurn(
            message,
            prompt_token_ids=(),
            response_token_ids=(),
            logprobs=None,
            stop_reason="tool_calls",
            text=raw,
            metadata={**turn.metadata, "raw_content": raw},
            usage=turn.usage,
        )


def classify(task_id: str, messages: list[dict], outputs: dict[str, bytes]) -> dict:
    check = task_id.rsplit("-", 1)[0]
    assistant = [m for m in messages if m["role"] == "assistant"]
    calls = [c for m in assistant for c in m.get("tool_calls") or []]
    observations = [m for m in messages if m["role"] == "tool"]
    text = "".join(m.get("content") or "" for m in assistant)
    expected = probe_nonce(task_id)
    final = (assistant[-1].get("content") or "").strip() if assistant else ""
    markup = "<tool_call" in text
    if check == "required_file":
        body = outputs.get(ANSWER_PATH, b"")
        label = "submitted" if body.strip() else ("markup_in_text" if markup else "missing_file")
        followed = bool(body.strip())
        right = "".join(body.decode(errors="replace").split()).lower() == expected
    else:
        tool = "run_command" if check == "tool_execution" else "fetch_url"
        mine = [c for c in calls if c["function"]["name"] == tool]
        if observations and mine:
            label = "executed" if check == "tool_execution" else "retrieved"
        elif mine:
            label = "not_executed"
        elif markup:
            label = "markup_in_text"
        else:
            label = "no_invocation" if check == "tool_execution" else "not_attempted"
        followed = label in {"executed", "retrieved"}
        right = final == expected
    thinking = "reasoning_emitted" if re.search(r"<\|?/?(start_)?think|end_think", text) else "respected"
    verdict = {
        "label": label,
        "protocol_compliance": followed,
        "submission_completeness": followed,
        "answer_correctness": right,
    }
    return {
        check: verdict,
        "thinking_disabled": {
            "label": thinking,
            "protocol_compliance": thinking == "respected",
            "submission_completeness": True,
            "answer_correctness": None,
        },
    }


async def run_one(engine, model, task, semaphore):
    spec = TaskRolloutSpec(
        task=task,
        harness="shell",
        task_machine=SHELLSIM_MACHINE if task.id.rsplit("-", 1)[0] != "url_loading" else None,
        verifier_machine=(
            SHELLSIM_MACHINE.model_copy(update={"backend": UNUSED_VERIFIER_BACKEND})
            if task.answer_type == AnswerType.FILE
            else None
        ),
        judge_connection=None,
        trace=TraceMode.MESSAGES,
        limits=LIMITS,
    )
    async with semaphore:
        try:
            graded = await engine.run_task(spec, model)
            error = None
        except GradedRolloutInterrupted as interrupted:
            graded = interrupted
            error = repr(interrupted.__cause__)
    rollout, grade = graded.rollout, graded.grade
    messages = list(rollout.conversations[-1].messages) if rollout.conversations else []
    return task, rollout, grade, messages, error


async def main(out_path: str) -> None:
    client = openai.AsyncOpenAI(base_url=os.environ["BASE"], api_key="unused", timeout=600)
    chat = ChatModel(
        client,
        os.environ["MODEL"],
        max_tokens=MAX_NEW_TOKENS,
        # Explicit sampling: without it vLLM uses the model's generation config, or temperature 1.0.
        extra_body={
            "temperature": float(os.environ["TEMPERATURE"]),
            "top_p": 1.0,
            "chat_template_kwargs": {"enable_thinking": False},
            "skip_special_tokens": False,
        },
        context_window=REQUEST_WINDOW_TOKENS,
    )
    model = HermesClientModel(chat)
    engine = RolloutEngine(
        {Backend.SHELLSIM: ShellSimMachineFactory(), UNUSED_VERIFIER_BACKEND: UnusedVerifierFactory()},
        {"shell": ShellHarness(command_timeout=30, tools={FETCH_ACTION_INTERFACE: FetchProvider()})},
    )
    variants, samples = int(os.environ["VARIANTS"]), int(os.environ["SAMPLES"])
    # File grading is patched to run in process; each task is attempted SAMPLES times.
    tasks = [
        t for t in probe_tasks(grader_environment=UNUSED_GRADER_ENVIRONMENT, variants=variants) for _ in range(samples)
    ]
    semaphore = asyncio.Semaphore(int(os.environ.get("CONCURRENCY", "32")))
    results = await asyncio.gather(*(run_one(engine, model, task, semaphore) for task in tasks))
    rows = []
    for uid, (task, rollout, grade, messages, error) in enumerate(results):
        check, variant = task.id.rsplit("-", 1)
        protocol = classify(task.id, messages, rollout.outputs)
        rows.append(
            {
                "model": os.environ.get("LABEL", os.environ["MODEL"]),
                "run": os.environ.get("RUN", ""),
                "uid": uid,
                "sample": uid % samples,
                "temperature": float(os.environ["TEMPERATURE"]),
                "task": task.id,
                "check": check,
                "variant": int(variant),
                "expected": probe_nonce(task.id),
                "instruction": task.context.events[0].content,
                "response": "\n".join(m.get("content") or "" for m in messages if m["role"] == "assistant"),
                "messages": messages,
                "stop_reason": rollout.stop_reason,
                "score": grade.reward,
                "verification": {
                    "status": str(grade.status),
                    "reason": grade.error,
                    "score": grade.reward,
                    "passed": None,
                },
                "protocol": protocol,
                "server_error": None if error is None else {"status_code": None, "message": error},
                "exception_type": None,
                "outputs": {k: v.decode(errors="replace") for k, v in rollout.outputs.items()},
            }
        )
    with open(out_path, "w") as handle:
        json.dump(rows, handle, indent=1)
    for check in ("required_file", "tool_execution", "url_loading"):
        mine = [r for r in rows if r["check"] == check]
        labels = {}
        for r in mine:
            labels[r["protocol"][check]["label"]] = labels.get(r["protocol"][check]["label"], 0) + 1
        print(check, labels, "correct", sum(1 for r in mine if r["score"] == 1.0), "of", len(mine))
    print(
        "thinking",
        {
            l: sum(1 for r in rows if r["protocol"]["thinking_disabled"]["label"] == l)
            for l in ("respected", "reasoning_emitted")
        },
    )
    print(
        "mean score", sum(r["score"] or 0 for r in rows) / len(rows), "errors", sum(1 for r in rows if r["server_error"])
    )
    await client.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
