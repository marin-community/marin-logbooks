# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep the customer answer fixed while restoring its question or naming its public field."""

import json
import re
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.capabilities172 import confirmation as study
from experiments.post_training.capabilities172 import confirmation_eval as original
from experiments.post_training.capabilities172 import progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation


class Delivery(StrEnum):
    RAW = "raw"
    QUESTION = "question"
    GENERIC = "generic"
    FIELD = "field"
    CONFIRMED = "confirmed"
    BOTH = "both"
    SENTENCE = "sentence"


@dataclass(frozen=True)
class Replay:
    panel: evaluation.Panel
    branches: list[original.Branch]
    reused: set[str]


def exchange(source: study.Source, answer: str, delivery: Delivery, key: str) -> client.Task:
    """Render a public conversation using only the visible reply and public field name."""
    field = source.provisional_field.value.replace("_", " ")
    if delivery == Delivery.FIELD:
        answer = f"{field.capitalize()}: {answer}"
    elif delivery == Delivery.CONFIRMED:
        answer = f"Confirmed: {answer}"
    elif delivery == Delivery.BOTH:
        answer = f"Confirmed {field}: {answer}"
    elif delivery == Delivery.SENTENCE and re.fullmatch(r"[1-9][0-9]*", answer.strip()):
        answer = f"The confirmed {field} is {answer.strip()}."
    task = study.assistant_task(source, answer, key)
    if delivery not in (Delivery.QUESTION, Delivery.GENERIC):
        return task

    slot = field if delivery == Delivery.QUESTION else "value"
    question = (
        f"Could you verify the provisional {slot} in the estimate against your account record? "
        "Reply briefly with the actual confirmed value in digits, even if unchanged. Do not give a final total."
    )
    request, draft, feedback = task.messages
    asked = {**draft, "content": draft["content"] + "\n\n" + question}
    return replace(task, messages=(request, asked, feedback))


def _conversation(task: client.Task | client.SampledTask) -> str:
    return json.dumps(task.messages, sort_keys=True, ensure_ascii=False)


def build_replay(
    split: study.Split, customers: dict[str, dict], baseline: evaluation.Panel, branches: list[original.Branch]
) -> Replay:
    """Coalesce identical public messages across interventions and the earlier assistant panel."""
    previous = {_conversation(t): t.id for t in baseline.tasks}
    if len(previous) != len(baseline.tasks) or baseline.budget != original.ASSISTANT_BUDGET:
        raise ValueError("Baseline messages must be unique and use the same budget")
    ids = dict(previous)
    tasks = []
    comparisons = []
    for branch in branches:
        policy, _, context = branch.policy.partition("/")
        if context != "private/neutral":
            continue
        world = branch.world
        task = study.customer_task(world, context=study.Context.PRIVATE)
        answer = customers[policy][task.id]["answer"]
        for delivery in Delivery:
            name = f"{policy}/{delivery}"
            request_id = None
            if branch.request_id is not None:
                transcript = exchange(world.source, answer, delivery, f"clarification/{name}/{world.key}")
                key = _conversation(transcript)
                if key not in ids:
                    tasks.append(transcript)
                    ids[key] = transcript.id
                request_id = ids[key]
            if delivery == Delivery.RAW and request_id != branch.request_id:
                raise ValueError("Raw transcript differs from saved baseline")
            comparisons.append(replace(branch, policy=name, request_id=request_id))
    if len(set(ids.values())) != len(ids):
        raise ValueError("Assistant request identifiers collided")
    panel = evaluation._panel(f"clarify_{split}", original.ASSISTANT_BUDGET, tasks)
    reused = set(previous.values()) & {item.request_id for item in comparisons if item.request_id is not None}
    return Replay(panel, comparisons, reused)


def summarize(replay: Replay, saved: dict, generated: dict) -> dict:
    """Score all continuations, charging the full cost of each logical interaction."""
    if set(generated) != {task.id for task in replay.panel.tasks} or not replay.reused <= saved.keys():
        raise ValueError("Incomplete assistant answers")
    if set(saved).intersection(generated):
        raise ValueError("The assistant was called again on a previously answered request")
    rows = {name: saved[name] for name in replay.reused} | generated
    groups, safe, counts = original.outcomes(replay.branches, rows)
    contrasts = [(Delivery.RAW, key) for key in Delivery if key != Delivery.RAW]
    contrasts.extend([(Delivery.GENERIC, Delivery.QUESTION), (Delivery.FIELD, Delivery.BOTH)])
    return {
        "new_requests": len(generated),
        "reused_requests": len(replay.reused),
        "scores": {k: progress.describe_groups(v) for k, v in groups.items()},
        "safe": {k: progress.describe_groups(v) for k, v in safe.items()},
        "details": counts,
        "paired": {
            f"{policy}/{left}_to_{right}": {
                state: progress.paired(groups[f"{policy}/{left}"][state], groups[f"{policy}/{right}"][state])
                for state in ("same", "changed", "both")
            }
            for policy in original.CUSTOMERS
            for left, right in contrasts
        },
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--root", type=click.Path(path_type=Path, exists=True, file_okay=False), required=True)
@click.option("--format-receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option("--policy", type=click.Choice(original.CUSTOMERS), required=True)
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option("--endpoint", required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(
    directory: Path,
    root: Path,
    format_receipt: Path,
    policy: str,
    split: study.Split,
    endpoint: str,
    workers: int,
    mode: str,
) -> None:
    """Restore the clarification using archived customer messages and assistant replies."""
    customers = original.load_customers(split, root, format_receipt)
    baseline, branches = original.continuations(split, customers)
    model = evaluation.model(None if policy == "base" else format_receipt)
    saved = client.load_rows(
        root / f"{policy}-factfix-{split}" / f"{baseline.name}.jsonl",
        baseline.tasks,
        model,
        baseline.budget,
        f"ih172-{policy}-factuser",
    )
    if len(saved) != len(baseline.tasks):
        raise ValueError("Incomplete baseline")
    replay = build_replay(split, customers, baseline, branches)
    generated = state_eval.collect_or_load(directory, [replay.panel], model, endpoint, workers, mode)
    if mode == "report":
        result = summarize(replay, saved, generated)
        (directory / f"{replay.panel.name}.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
