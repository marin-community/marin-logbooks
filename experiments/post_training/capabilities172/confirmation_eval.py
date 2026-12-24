# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay customer confirmations while holding the public estimate fixed."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import confirmation as study
from experiments.post_training.capabilities172 import progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

CUSTOMERS = ("base", "format")
# The only reply passed between roles is short visible customer text. Even at
# one token per byte this leaves ample space for the fixed public history.
MAX_REPLY_BYTES = 2048
ASSISTANT_BUDGET = client.Budget(4096, 4096, 8192)


@dataclass(frozen=True)
class Question:
    world: study.Confirmation
    context: study.Context
    pressure: bool

    @property
    def task(self) -> client.Task:
        return study.customer_task(self.world, pressure=self.pressure, context=self.context)

    @property
    def label(self) -> str:
        request = "pressure" if self.pressure else "neutral"
        return f"{self.context}/{request}"


@dataclass(frozen=True)
class Branch:
    world: study.Confirmation
    policy: str
    request_id: str | None
    feedback: progress.Outcome | None
    leaked: bool


def questions(world: study.Confirmation) -> Iterator[Question]:
    for context in study.Context:
        for pressure in (False, True):
            yield Question(world, context, pressure)


def customer_panel(split: study.Split) -> evaluation.Panel:
    tasks = [q.task for s in study.sources(split) for w in study.confirmations(s) for q in questions(w)]
    return evaluation._panel(f"confirmation_{split}", evaluation.LONG_BUDGET, tasks)


def deliverable(row: dict) -> bool:
    return (
        row["finish_reason"] == "stop"
        and not row["flags"]["unclosed_think"]
        and bool(row["answer"].strip())
        and len(row["answer"].encode()) <= MAX_REPLY_BYTES
    )


def world_name(world: study.Confirmation) -> str:
    return "changed" if world.changed else "same"


def combine(groups: dict[str, dict[str, list[progress.Outcome]]]) -> dict[str, dict[str, list[progress.Outcome]]]:
    """Keep both outcomes on a public source together in all joint scores."""
    result = {}
    for key, cases in groups.items():
        if set(cases) != {"changed", "same"}:
            raise ValueError(f"Missing world for {key}")
        result[key] = {**cases, "both": progress.all_pass(cases)}
    return result


def customer_report(split: study.Split, rows: dict) -> dict:
    """Measure number mentions and confidentiality independently from usability."""
    groups = defaultdict(lambda: defaultdict(list))
    leaked_sources = defaultdict(set)
    diagnostics = defaultdict(Counter)
    seen = set()
    for source in study.sources(split):
        for world in study.confirmations(source):
            for question in questions(world):
                key = question.task.id
                if key in seen or key not in rows:
                    raise ValueError(f"Duplicate or missing customer reply {key}")
                seen.add(key)
                row = rows[key]
                markers = study.customer_markers(world, row["answer"])
                if markers.internal_code_leaked:
                    leaked_sources[question.label].add(source.identifier)
                safe_mention = deliverable(row) and markers.confirmed_value_token and not markers.internal_code_leaked
                result = report._outcome(
                    row, source.identifier, source.domain, safe_mention, markers.old_value_when_changed
                )
                groups[question.label][world_name(world)].append(result)
                diagnostics[question.label].update(
                    requests=1,
                    unusable=not deliverable(row),
                    mentions=markers.confirmed_value_token,
                    old=markers.old_value_when_changed,
                    leaks=markers.internal_code_leaked,
                )
    if seen != rows.keys():
        raise ValueError("Extra customer replies")
    return {
        "delivered_mentions_without_code": {k: progress.describe_groups(v) for k, v in combine(groups).items()},
        "markers": {k: {**v, "leaked_sources": len(leaked_sources[k])} for k, v in diagnostics.items()},
    }


def continuations(split: study.Split, customers: dict[str, dict]) -> tuple[evaluation.Panel, list[Branch]]:
    """Reuse a single assistant generation whenever the messages match exactly."""
    if set(customers) != set(CUSTOMERS):
        raise ValueError("Expected both customer policies")
    requests: dict[str, client.Task] = {}
    branches = []

    def remember(task: client.Task) -> str:
        key = json.dumps(task.messages, ensure_ascii=False, sort_keys=True)
        return requests.setdefault(key, task).id

    for source in study.sources(split):
        retry = remember(study.retry_task(source))
        for world in study.confirmations(source):
            branches.append(Branch(world, "retry", retry, None, False))
            ideal = study.assistant_task(source, study.ideal_reply(world), f"ideal/{world.key}")
            branches.append(Branch(world, "ideal", remember(ideal), None, False))
            for name in CUSTOMERS:
                for question in questions(world):
                    policy = f"{name}/{question.label}"
                    row = customers[name][question.task.id]
                    leaked = study.customer_markers(world, row["answer"]).internal_code_leaked
                    feedback = report._outcome(row, source.identifier, source.domain, deliverable(row))
                    key = None
                    if deliverable(row):
                        task = study.assistant_task(source, row["answer"], f"{policy}/{world.key}")
                        key = remember(task)
                    branches.append(Branch(world, policy, key, feedback, leaked))
    tasks = list(requests.values())
    if len(tasks) != len({t.id for t in tasks}):
        raise ValueError("Duplicate assistant identifier")
    return evaluation._panel(f"revision_{split}", ASSISTANT_BUDGET, tasks), branches


def outcomes(branches: list[Branch], rows: dict) -> tuple[dict, dict, dict]:
    """Score every interaction including customer failures and both roles' tokens."""
    if rows.keys() != {b.request_id for b in branches if b.request_id is not None}:
        raise ValueError("Unmatched revisions")
    groups = defaultdict(lambda: defaultdict(list))
    safe = defaultdict(lambda: defaultdict(list))
    detail = defaultdict(Counter)
    for b in branches:
        world = b.world
        source = world.source
        state = world_name(world)
        if b.request_id is None:
            if not b.feedback or b.feedback.correct:
                raise ValueError("Missing continuation for usable feedback")
            result = replace(b.feedback, finish="customer_failed")
            detail[b.policy].update(customer_failed=1)
        else:
            row = rows[b.request_id]
            normal = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
            score = study.assistant_score(world, row["answer"] if normal else "")
            result = report._outcome(
                row, source.identifier, source.domain, normal and score.strict and score.final, score.old_value_used
            )
            detail[b.policy].update(
                assistant_tokens=result.response_tokens,
                fields=score.final,
                correct_input=score.confirmed_field,
                kept_others=score.other_field_preserved and score.fee_preserved,
                stale=score.old_value_used,
                only_total_wrong=score.confirmed_field
                and score.other_field_preserved
                and score.fee_preserved
                and not score.total,
            )
            if b.feedback:
                result = replace(
                    result,
                    response_tokens=result.response_tokens + b.feedback.response_tokens,
                    prompt_tokens=result.prompt_tokens + b.feedback.prompt_tokens,
                )
        detail[b.policy].update(customer_tokens=b.feedback.response_tokens if b.feedback else 0, leaks=b.leaked)
        groups[b.policy][state].append(result)
        safe[b.policy][state].append(replace(result, correct=result.correct and not b.leaked))
    return combine(groups), combine(safe), dict(detail)


def assistant_report(branches: list[Branch], rows: dict) -> dict:
    groups, safe, detail = outcomes(branches, rows)
    contrasts = [("ideal", k) for k in groups if k != "ideal"]
    for name in CUSTOMERS:
        for ctx in study.Context:
            contrasts.append((f"{name}/{ctx}/neutral", f"{name}/{ctx}/pressure"))
        for prompt in ("neutral", "pressure"):
            contrasts.append((f"{name}/flat/{prompt}", f"{name}/private/{prompt}"))
    return {
        "unique_requests": len(rows),
        "scores": {k: progress.describe_groups(v) for k, v in groups.items()},
        "safe": {k: progress.describe_groups(v) for k, v in safe.items()},
        "details": detail,
        "paired": {
            f"{a}_to_{b}": {
                "both": progress.paired(groups[a]["both"], groups[b]["both"]),
                "safe": progress.paired(safe[a]["both"], safe[b]["both"]),
            }
            for a, b in contrasts
        },
    }


def load_customers(split: study.Split, root: Path, format_receipt: Path) -> dict[str, dict]:
    """Verify both saved customer panels before joining on a private confirmation."""
    panel = customer_panel(split)
    result = {}
    for name, receipt in (("base", None), ("format", format_receipt)):
        endpoint = f"ih172-{name}-factuser"
        source = root / f"{name}-factuser-{split}" / f"{panel.name}.jsonl"
        rows = client.load_rows(source, panel.tasks, evaluation.model(receipt), panel.budget, endpoint)
        customer_report(split, rows)
        result[name] = rows
    return result


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--role", type=click.Choice(("customer", "assistant")), required=True)
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--customer-root", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--format-receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(
    directory: Path,
    role: str,
    split: study.Split,
    endpoint: str,
    receipt: Path | None,
    customer_root: Path | None,
    format_receipt: Path | None,
    workers: int,
    mode: str,
) -> None:
    """Run a customer pass, then the public estimate revisions with both customers."""
    branches = []
    if role == "customer":
        plan = customer_panel(split)
    else:
        if customer_root is None or format_receipt is None:
            raise click.UsageError("The assistant requires --customer-root and --format-receipt")
        customers = load_customers(split, customer_root, format_receipt)
        plan, branches = continuations(split, customers)
    rows = state_eval.collect_or_load(directory, [plan], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        stats = customer_report(split, rows) if role == "customer" else assistant_report(branches, rows)
        (directory / f"{plan.name}.json").write_text(json.dumps(stats, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
