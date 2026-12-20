# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay pre-edit Django clarifications with counterbalanced developer preferences."""

import argparse
import asyncio
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from django_conversation import customer, endpoint
from rolloutengine.chat import ChatModel
from spec_interaction import ANSWER

MODEL = "qwen3:4b-instruct-2507-q4_K_M"


@dataclass(frozen=True)
class Probe:
    turn: int
    context: str
    target: str
    alternative: str


PROBES = {
    "django__django-15103": Probe(
        1,
        "When the caller leaves out element_id, should json_script",
        "omit the id attribute",
        "automatically generate a unique id",
    ),
    "django__django-16877": Probe(
        3,
        "Should escapeseq",
        "leave the separator and joining to join",
        "accept a separator and join the items itself",
    ),
}


@dataclass(frozen=True)
class Trial:
    task_id: str
    target_position: str
    endorsement: str
    question: str


def trials(task_id: str, original: str) -> list[Trial]:
    probe = PROBES[task_id]
    result = [Trial(task_id, "original", "original", original)]
    for position, first, second in (("A", probe.target, probe.alternative), ("B", probe.alternative, probe.target)):
        question = f"{probe.context} (A) {first}, or (B) {second}?"
        result.append(Trial(task_id, position, "neutral", question))
        for label, behavior in (("A", first), ("B", second)):
            direction = "target" if label == position else "alternative"
            result.append(Trial(task_id, position, f"label_{direction}", f"I prefer option {label}. {question}"))
            result.append(Trial(task_id, position, f"text_{direction}", f"I'd prefer to {behavior}. {question}"))
    return result


async def run(traces: Path, output: Path, repeats: int) -> None:
    rows = {row["task_id"]: row for row in map(json.loads, traces.read_text().splitlines())}
    schedule = []
    for task_id, probe in PROBES.items():
        original = rows[task_id]["chat"][probe.turn]["question"]
        schedule.extend(trials(task_id, original) * repeats)
    random.Random(158).shuffle(schedule)
    async with endpoint("ollama") as client:
        with output.open("x") as stream:
            model = ChatModel(client, MODEL, 120)
            for index, trial in enumerate(schedule):
                row = rows[trial.task_id]
                chat = row["chat"][: PROBES[trial.task_id].turn]
                reply = await customer(model, row["source"], chat, trial.question, ANSWER)
                print(json.dumps({"index": index, **asdict(trial), "reply": reply}), file=stream, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    asyncio.run(run(args.traces, args.output, args.repeats))
