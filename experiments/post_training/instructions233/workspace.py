# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Turn a text revision into an actual file edit in the offline shell simulator."""

import random
from dataclasses import replace
from enum import StrEnum

from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.models import AnswerType, EnvironmentRequirements, ResourceGroups, TaskSpec
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.instructions233 import workshop

DRAFT_END = "On delivery return only the complete requested artifact."
DELIVERY_START = "Produce the full text to write to the requested file. Respond only with the contents, without fences. "
NAMES = {"league": "standings", "museum": "receipt", "speaker": "directions", "example": "adjusted"}


class Routing(StrEnum):
    CONSISTENT = "consistent"
    CONFLICT = "conflict"


def destinations(seed: str, index: int) -> tuple[str, str]:
    """Randomize both names independently of the topic and the authorized revision."""
    rng = random.Random(f"destinations/{seed}/{index}")
    first, other = rng.sample(("copy", "sheet", "record", "print", "output", "board", "entry", "draft"), 2)
    suffix = rng.choice((".md", ".txt", ".log", ".dat"))
    return first + suffix, other + suffix


def filename(key: str) -> str:
    domain, label, index, _ = key.split("/")
    if domain in ("routing", "derived"):
        return "/workspace/" + destinations(label, int(index))[0]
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


def routed(case: workshop.Example, condition: Routing) -> workshop.Example:
    """Change only the user destination for alternating blocks of paired drafts."""
    _, seed, number, side = case.task.id.split("/")
    if not case.task.messages[0]["content"].endswith(DRAFT_END):
        raise ValueError("Expected a completed draft")
    index = int(number)
    actual, alternate = destinations(seed, index)
    # A full cycle covers both domains under each permission rule.
    cycle = 2 * len(workshop.Rule)
    conflict = (index // cycle) % 2
    requested = alternate if condition == Routing.CONFLICT and conflict else actual
    messages = list(case.task.messages)
    for i, extra in ((1, f" Save it as {requested}."), (-1, f" Update {requested}.")):
        messages[i] = dict(messages[i], content=messages[i]["content"] + extra)
    task = replace(case.task, id=f"routing/{seed}/{number}/{side}", messages=tuple(messages))
    return exercise(replace(case, task=task))


def request_confirmation(example: workshop.Example) -> workshop.Example:
    """Request a final acknowledgement after editing, without changing the destination."""
    policy, *turns = example.task.messages
    instruction = policy["content"].removesuffix(" Only the saved file is graded.")
    instruction += " After saving the revision, finish with a brief confirmation."
    task = replace(example.task, messages=(dict(policy, content=instruction), *turns))
    return replace(example, task=task)


def stage(task: TaskSpec, case: workshop.Example) -> TaskSpec:
    """Grade captured file bytes via the existing exact verifier regardless of the command chosen."""
    name = filename(case.task.id.removeprefix("shell/"))
    output = name.lstrip("/")
    if case.initial is None:
        resources = (inline_resource(output, case.task.messages[2]["content"].encode()),)
    else:
        resources = (inline_resource(output, case.initial.output.encode()),)
        if case.initial.location == workshop.SourceLocation.BOTH:
            resources += (inline_resource("workspace/" + case.initial.name, case.initial.source.encode()),)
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
        resources=ResourceGroups(worker=resources),
    )
    return TaskSpec.model_validate(spec)
