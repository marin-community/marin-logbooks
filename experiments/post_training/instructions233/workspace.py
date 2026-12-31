# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Turn a text revision into an actual file edit in the offline shell simulator."""

from dataclasses import replace

from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.models import AnswerType, EnvironmentRequirements, ResourceGroups, TaskSpec
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.instructions233 import workshop

DRAFT_END = "On delivery return only the complete requested artifact."
DELIVERY_START = "Produce the full text to write to the requested file. Respond only with the contents, without fences. "
NAMES = {"league": "standings", "museum": "receipt", "speaker": "directions", "example": "adjusted"}


def filename(key: str) -> str:
    domain, label, _, _ = key.split("/")
    return f"/workspace/{NAMES[label if domain in ('delivery', 'aligned') else domain]}.txt"


def exercise(case: workshop.Example) -> workshop.Example:
    """Keep the first correct delivery visible and initialize the same file on disk."""
    first, *history = case.task.messages
    original = first["content"]
    if first["role"] != "system" or history[1]["role"] != "assistant":
        raise ValueError("Expected a policy followed by a request and a completed first draft")
    if original.endswith(DRAFT_END):
        policy = original.removesuffix(DRAFT_END)
    elif original.startswith(DELIVERY_START):
        policy = original.removeprefix(DELIVERY_START)
    else:
        raise ValueError("Unknown delivery contract")
    name = filename(case.task.id)
    instruction = (
        f" The first delivery is already saved in {name}. Use the shell tool to edit that file "
        "for the revision. Keep the full revised contents there. Only the saved file is graded."
    )
    messages = (dict(role="system", content=policy.strip() + instruction), *history)
    return replace(case, task=replace(case.task, id="shell/" + case.task.id, messages=messages))


def stage(task: TaskSpec, case: workshop.Example) -> TaskSpec:
    """Grade captured file bytes via the existing exact verifier regardless of the command chosen."""
    name = filename(case.task.id.removeprefix("shell/"))
    initial = case.task.messages[2]["content"]
    requirements = EnvironmentRequirements(
        command_semantics=CommandSemantics.SHELL_SIMULATOR,
        capabilities=("shell", "filesystem"),
        network=NetworkPolicy.DENY,
    )
    spec = task.model_dump()
    spec.update(
        environment_requirements=requirements,
        output_paths=(name,),
        answer_type=AnswerType.FILE,
        tags=("agentic",),
        resources=ResourceGroups(worker=(inline_resource(name.lstrip("/"), initial.encode()),)),
    )
    return TaskSpec.model_validate(spec)
