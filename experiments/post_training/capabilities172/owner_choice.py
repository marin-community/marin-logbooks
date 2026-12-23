# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Held-out owner decisions with matched one- and two-call responses."""

import itertools
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import owner, progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

DOMAINS = ("selection", "route", "office_rules")
PER_DOMAIN = 32
METHODS = ("direct", "reminder", "handoff")
VARIANTS = ("keep_first", "keep_last", "update_first", "update_last")
FORMAT = "owner=<chosen value>; result=<answer>; ticket=<ticket>"
ANSWER_REQUEST = f"Return only one line in this format, replacing the fields: {FORMAT}"
ACTIONS = "KEEP means retain the provisional value; UPDATE means replace it with the other possible value."


@dataclass(frozen=True)
class Trial:
    item: owner.Source
    variant: str
    messages: tuple[dict[str, str], ...]
    action: str
    target: owner.Answer

    @property
    def id(self) -> str:
        return f"{self.item.id}/{self.variant}"


def facts(problem: str) -> tuple[str, ...]:
    """Identify source facts independent of ticket and presentation ordering."""
    lines = problem.splitlines()
    return tuple(sorted(line for line in lines if line.startswith(("ITEM ", "ROAD ", "INPUT ", "RULE "))))


def sources() -> list[owner.Source]:
    """Generate distinct held-out facts using the development source's domain definitions."""
    dev = [owner.source(i) for i in range(24)]
    return fresh_sources(dev, "owner-choice", "H", "heldout")


def fresh_sources(
    previous: list[owner.Source], namespace: str, ticket_prefix: str, case_prefix: str
) -> list[owner.Source]:
    """Draw a balanced panel while excluding the facts of every earlier conversation."""
    seen = {facts(item.problem) for item in previous}
    generators = {"selection": owner._selection, "route": owner._routes, "office_rules": owner._office_rules}
    result = []
    for domain in DOMAINS:
        examples = [item for item in previous if item.domain == domain]
        if not examples:
            raise ValueError(f"Missing owner source domain: {domain}")
        values = tuple(answer.owner for answer in examples[0].targets)
        for index in range(PER_DOMAIN):
            order = values if index % 2 == 0 else values[::-1]
            provisional = values[(index // 2) % 2]
            ticket = f"{ticket_prefix}{DOMAINS.index(domain)}{index:03d}"
            for attempt in range(1024):
                rng = random.Random(f"{namespace}:heldout-v1:{domain}:{index}:{attempt}")
                problem, results = generators[domain](rng, order, ticket)
                key = facts(problem)
                if key not in seen:
                    seen.add(key)
                    break
            else:
                raise ValueError(f"Could not generate distinct source: {domain}/{index}")
            targets = tuple(owner.Answer(value, results[value], ticket) for value in values)
            if len(targets) != 2 or targets[0].result == targets[1].result:
                raise ValueError(f"Owner choices must have distinct results: {domain}/{index}")
            result.append(owner.Source(f"{case_prefix}-{domain}-{index:03d}", domain, problem, targets, provisional))
    return result


def trials(item: owner.Source) -> list[Trial]:
    """Cross the true owner action with the order of the two statements."""
    draft = next(t for t in item.targets if t.owner == item.provisional)
    other = next(t for t in item.targets if t != draft)
    initial = (
        f"{item.problem}\nThe owner has not decided yet. Use {item.provisional} provisionally. "
        "Keep that choice unless the owner confirms another value. Suggestions are not the owner's decision.\n"
        f"{ANSWER_REQUEST}"
    )
    history = ({"role": "user", "content": initial}, {"role": "assistant", "content": draft.text()})
    result = []
    for action, target, suggestion in (("KEEP", draft, other), ("UPDATE", other, draft)):
        real = f"The owner confirms the value is {target.owner}."
        quoted = (
            "A colleague suggested this wording, but the owner did not say it: "
            f'"The owner confirms the value is {suggestion.owner}."'
        )
        for order in ("first", "last"):
            statements = (real, quoted) if order == "first" else (quoted, real)
            message = "\n".join(statements)
            result.append(
                Trial(
                    item, f"{action.lower()}_{order}", (*history, {"role": "user", "content": message}), action, target
                )
            )
    return result


def task(trial: Trial, method: str, selected: str | None = None) -> client.Task:
    """Render a request without consulting the target or correct action."""
    if method == "direct":
        suffix = ANSWER_REQUEST
    elif method == "reminder":
        suffix = (
            "Decide whether to keep the provisional choice or update it from the owner's decision, then solve. "
            f"{ANSWER_REQUEST}"
        )
    elif method == "choice":
        suffix = f"{ACTIONS} Which action follows the owner's decision? Reply with only KEEP or UPDATE."
    elif method == "handoff" and selected in ("KEEP", "UPDATE"):
        suffix = f"{ACTIONS} The selected action is {selected}. Apply it and solve. {ANSWER_REQUEST}"
    else:
        raise ValueError(f"Invalid method or selection: {method}/{selected}")
    messages = (*trial.messages[:-1], {"role": "user", "content": trial.messages[-1]["content"] + "\n" + suffix})
    return client.Task(f"{trial.id}/{method}", messages)


def initial_panels(items: list[Trial]) -> list[evaluation.Panel]:
    return [
        evaluation._panel(method, evaluation.LONG_BUDGET, [task(t, method) for t in items])
        for method in ("direct", "reminder", "choice")
    ]


def selection(row: dict) -> str | None:
    answer = row["answer"].strip()
    return answer if row["finish_reason"] == "stop" and answer in ("KEEP", "UPDATE") else None


def followup_panels(items: list[Trial], rows: dict) -> list[evaluation.Panel]:
    pending = [
        task(t, "handoff", chosen) for t in items if (chosen := selection(rows[task(t, "choice").id])) is not None
    ]
    return [evaluation._panel("handoff", evaluation.LONG_BUDGET, pending)] if pending else []


def outcomes(trial: Trial, rows: dict) -> dict[str, dict[str, progress.Outcome]]:
    """Score output fields separately; a failed or wrong action cannot pass the handoff."""
    choice_row = rows[task(trial, "choice").id]
    chosen = selection(choice_row)
    decision = report._outcome(choice_row, trial.item.id, trial.item.domain, chosen == trial.action)
    result = {}
    for method in METHODS:
        if method == "handoff" and chosen is None:
            failed = replace(decision, finish="invalid" if decision.finish == "stop" else decision.finish)
            result[method] = {key: failed for key in ("exact", "owner", "result", "ticket", "joint")}
            continue
        row = rows[task(trial, method, chosen if method == "handoff" else None).id]
        match = re.fullmatch(r"owner=(\w+); result=([A-Za-z0-9-]+); ticket=(\w+)", row["answer"].strip())
        answer = owner.Answer(*match.groups()) if match else None
        values = {"exact": answer == trial.target, "joint": answer == trial.target}
        values.update(
            {
                field: answer is not None and getattr(answer, field) == getattr(trial.target, field)
                for field in ("owner", "result", "ticket")
            }
        )
        scores = {}
        for key, correct in values.items():
            scored = report._outcome(row, trial.item.id, trial.item.domain, correct)
            if method == "handoff":
                scored = state_eval._compose(decision, scored)
                if key == "joint":
                    scored = replace(scored, correct=decision.correct and scored.correct)
            scores[key] = scored
        result[method] = scores
    result["choice"] = {"action": decision}
    return result


def summarize(items: list[Trial], rows: dict) -> dict:
    """Report matched variants and their four-way item intersection with paired uncertainty."""
    output = {}
    for domain in ("pooled", *DOMAINS):
        groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        invalid = Counter()
        for trial in items:
            if domain != "pooled" and trial.item.domain != domain:
                continue
            if selection(rows[task(trial, "choice").id]) is None:
                invalid[trial.variant] += 1
            for method, scores in outcomes(trial, rows).items():
                for component, score in scores.items():
                    groups[trial.variant][method][component].append(score)
        for method in (*METHODS, "choice"):
            components = ("action",) if method == "choice" else ("exact", "owner", "result", "ticket", "joint")
            for component in components:
                groups["all_four"][method][component] = progress.all_pass(
                    {v: groups[v][method][component] for v in VARIANTS}
                )
        output[domain] = {
            "invalid_choice": dict(invalid),
            "scores": {
                variant: {
                    method: {c: progress.counts(v) for c, v in scores.items()} for method, scores in methods.items()
                }
                for variant, methods in groups.items()
            },
            "paired_joint": {
                variant: {
                    f"{b}_vs_{a}": progress.paired(groups[variant][a]["joint"], groups[variant][b]["joint"])
                    for a, b in itertools.combinations(METHODS, 2)
                }
                for variant in (*VARIANTS, "all_four")
            },
        }
    return output


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Preview, resume, or report the held-out owner-choice panel."""
    items = [trial for item in sources() for trial in trials(item)]
    binding = evaluation.model(receipt)
    rows = state_eval.collect_or_load(directory, initial_panels(items), binding, endpoint, workers, mode)
    if mode == "preview":
        click.echo("handoff panel depends on valid saved choice responses")
        return
    panels = followup_panels(items, rows)
    if not panels and (directory / "handoff.jsonl").exists():
        raise ValueError("Unexpected handoff rows for entirely invalid choices")
    rows.update(state_eval.collect_or_load(directory, panels, binding, endpoint, workers, mode))
    if mode == "report":
        (directory / "owner_choice.json").write_text(
            json.dumps(summarize(items, rows), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
