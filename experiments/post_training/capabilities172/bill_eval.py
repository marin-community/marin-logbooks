# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay feedback choices on the same itemized estimates and assistant continuations."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import itemized_eval as customer
from experiments.post_training.capabilities172 import itemized_owner as owner
from experiments.post_training.capabilities172 import itemized_repair as repair
from experiments.post_training.capabilities172 import progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report


@dataclass(frozen=True)
class Request:
    """The chosen follow-up, including what the customer spent deciding."""

    action: str
    prompt_tokens: int = 0
    response_tokens: int = 0


@dataclass(frozen=True)
class Result:
    strict: progress.Outcome
    fields: bool
    damaged_fields: int


def panel(split: owner.Split) -> evaluation.Panel:
    tasks = [repair.followup(draft, cue) for draft in repair.drafts(split) for cue in repair.Cue]
    return evaluation._panel(f"bills_{split}", evaluation.LONG_BUDGET, tasks)


def requests(split: owner.Split, rows: dict, prompt: str, order: int) -> dict[tuple[str, repair.View], Request]:
    """Decode the decisions made with one wording and one menu order."""
    choices = {}
    for trial in customer.trials(split):
        if trial.order != order or trial.prompt != prompt or trial.view not in customer.ITEMS:
            continue
        row = rows[trial.task.id]
        usage = row["usage"]
        key = trial.case.identifier, repair.View(trial.view.removeprefix("itemized_"))
        choices[key] = Request(customer.action(trial.original, row), usage["prompt_tokens"], usage["completion_tokens"])
    return choices


def continuation(draft: repair.Draft, row: dict) -> Result:
    """Require a normal final answer and check the four fields independently."""
    score = repair.score(draft, row["answer"])
    complete = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
    solved = complete and score.final
    outcome = report._outcome(row, draft.case, draft.family, score.strict and solved)
    lost = score.changed_correct_fields if complete else repair.score(draft, "").changed_correct_fields
    return Result(outcome, solved, lost)


def finish(draft: repair.Draft, request: Request, replies: dict[repair.Cue, Result]) -> Result:
    """Acceptance preserves the draft. An invalid choice fails and generates no new answer."""
    if request.action in ("accept", "invalid"):
        accepted = request.action == "accept" and draft.view == repair.View.GOOD
        out = progress.Outcome(draft.case, draft.family, accepted, False, request.action, 0, 0)
        result = Result(out, accepted, 0)
    else:
        result = replies[repair.Cue(request.action)]
    out = result.strict
    return replace(
        result,
        strict=replace(
            out,
            prompt_tokens=out.prompt_tokens + request.prompt_tokens,
            response_tokens=out.response_tokens + request.response_tokens,
        ),
    )


def summarize(
    first: list[repair.Draft],
    rows: dict,
    policies: dict[str, dict[tuple[str, repair.View], Request]],
) -> dict:
    """Report preservation, repair, and cost for fixed cues and selected feedback."""
    keys = {(d.case, d.view) for d in first}
    expected = {repair.followup(d, c).id for d in first for c in repair.Cue}
    if not keys or len(keys) != len(first) or len(expected) != len(first) * len(repair.Cue) or rows.keys() != expected:
        raise ValueError("Expected a single response per estimate, view and cue")
    fixed = {cue.value: {k: Request(cue.value) for k in keys} for cue in repair.Cue}
    # This diagnostic knows the cause. No customer sees the reference.
    fixed["oracle"] = {k: Request("accept" if k[1] == repair.View.GOOD else k[1].value) for k in keys}
    if fixed.keys() & policies.keys() or any(p.keys() != keys for p in policies.values()):
        raise ValueError("Overlapping policy names or mismatched customer bills")
    groups = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    for draft in first:
        replies = {c: continuation(draft, rows[repair.followup(draft, c).id]) for c in repair.Cue}
        good = draft.view == repair.View.GOOD
        for name, choices in (fixed | policies).items():
            request = choices[draft.case, draft.view]
            result = finish(draft, request, replies)
            item = result.strict
            groups[name][draft.view.value].append(item)
            counts[name].update(
                accepted=request.action == "accept",
                invalid=request.action == "invalid",
                wrong_accepted=request.action == "accept" and not good,
                correct_reopened=good and request.action not in ("accept", "invalid"),
                customer_tokens=request.response_tokens,
                assistant_tokens=item.response_tokens - request.response_tokens,
                fields=result.fields,
                damaged_fields=result.damaged_fields,
                repaired=not good and item.correct,
                lost_good=good and not item.correct,
            )
    joint = {name: progress.all_pass(dict(group)) for name, group in groups.items()}
    errors = {name: progress.all_pass({k: v for k, v in group.items() if k != "good"}) for name, group in groups.items()}
    return {
        "by_view": {name: progress.describe_groups(dict(group)) for name, group in groups.items()},
        "details": {name: dict(c) for name, c in counts.items()},
        "all": progress.describe_groups(joint),
        "errors": progress.describe_groups(errors),
        "paired": {
            f"{left}_to_{right}/{part}": progress.paired(score[left], score[right])
            for part, score in (("all", joint), ("errors", errors))
            for left in ("retry", "rate", "math")
            for right in joint
            if left != right
        },
    }


def replay(split: owner.Split, root: Path, format_receipt: Path, rows: dict) -> dict:
    """Verify the archived owner requests before joining on case and view."""
    plan = customer.panel(split)
    policies = {}
    for name, receipt, prompt in (("base", None, "plain"), ("format", format_receipt, "generic")):
        source = root / f"{name}-itemized-{split}" / f"{plan.name}.jsonl"
        judgments = client.load_rows(
            source, plan.tasks, evaluation.model(receipt), plan.budget, f"ih172-{name}-itemized"
        )
        for order in customer.ORDERS:
            policies[f"{name}_{order}"] = requests(split, judgments, prompt, order)
    return summarize(repair.drafts(split), rows, policies)


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
@click.option("--customer-root", type=click.Path(path_type=Path, exists=True, file_okay=False), required=True)
@click.option("--format-receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
def main(
    directory: Path,
    split: owner.Split,
    endpoint: str,
    receipt: Path | None,
    workers: int,
    mode: str,
    customer_root: Path,
    format_receipt: Path,
) -> None:
    """Fork the four continuations and replay both customers without sampling the assistant again."""
    plan = panel(split)
    rows = state_eval.collect_or_load(directory, [plan], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        data = replay(split, customer_root, format_receipt, rows)
        (directory / f"{plan.name}.json").write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
