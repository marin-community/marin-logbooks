# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Use a late owner decision to revise a provisional draft or keep it unchanged."""

import asyncio
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress, transfer_report
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation

_DOMAINS = ("selection", "route", "office_rules")
_PER_DOMAIN = 8


class Condition(StrEnum):
    RETRY = "retry"
    FEEDBACK = "feedback"
    QUOTE = "quote"
    SOLUTION = "solution"
    DIRECT = "direct"


@dataclass(frozen=True)
class Answer:
    owner: str
    result: str
    ticket: str

    def text(self) -> str:
        return f"owner={self.owner}; result={self.result}; ticket={self.ticket}"


@dataclass(frozen=True)
class Trial:
    id: str
    source_id: str
    domain: str
    condition: Condition
    messages: tuple[dict[str, str], ...]
    target: Answer
    provisional: str


@dataclass(frozen=True)
class Source:
    id: str
    domain: str
    problem: str
    targets: tuple[Answer, Answer]
    provisional: str


_FORMAT = (
    "Use the following single line. Replace the bracketed fields and omit the brackets. "
    "owner=<chosen value>; result=<answer>; ticket=<ticket>"
)


def _selection(rng: random.Random, order: tuple[str, str], ticket: str) -> tuple[str, dict[str, str]]:
    labels = list("ABCDEF")
    rng.shuffle(labels)
    rows = []
    best: dict[str, str] = {}
    for owner, group in zip(("RED", "BLUE"), (labels[:3], labels[3:]), strict=True):
        ranks = rng.sample(range(1, 20), 3)
        rows.extend((label, owner, rank) for label, rank in zip(group, ranks, strict=True))
        best[owner] = min(zip(ranks, group, strict=True))[1]
    rng.shuffle(rows)
    table = "\n".join(f"ITEM {label} {owner} {rank}" for label, owner, rank in rows)
    text = (
        "Choose the lowest numbered rank in the owner's class. Give only its item letter as the result. "
        f"The possible classes are {order[0]} and {order[1]}. "
        "Each item has its class and rank below. Keep the ticket unchanged.\n"
        f"{table}\nTICKET {ticket}"
    )
    return text, best


def _routes_by_cost(edges: list[tuple[str, str, int]]) -> list[tuple[int, tuple[str, ...]]]:
    graph: dict[str, list[tuple[str, int]]] = {node: [] for node in "SABCT"}
    for a, b, cost in edges:
        graph[a].append((b, cost))
        graph[b].append((a, cost))
    paths: list[tuple[int, tuple[str, ...]]] = []

    def visit(node: str, path: tuple[str, ...], cost: int) -> None:
        if node == "T":
            paths.append((cost, path))
            return
        for neighbor, weight in graph[node]:
            if neighbor not in path:
                visit(neighbor, (*path, neighbor), cost + weight)

    visit("S", ("S",), 0)
    return paths


def _routes(rng: random.Random, order: tuple[str, str], ticket: str) -> tuple[str, dict[str, str]]:
    # Enumerate simple paths so the generator rejects ambiguous shortest routes.
    for _ in range(1024):
        roads = [
            ("S", "A"),
            ("S", "B"),
            ("S", "C"),
            ("A", "B"),
            ("A", "C"),
            ("B", "C"),
            ("A", "T"),
            ("B", "T"),
            ("C", "T"),
        ]
        edges = [(a, b, rng.randint(1, 18)) for a, b in roads]
        paths = _routes_by_cost(edges)
        options = {owner: sorted(p for p in paths if owner in p[1]) for owner in ("A", "B")}
        if all(len(v) > 1 and v[0][0] < v[1][0] for v in options.values()) and options["A"][0][1] != options["B"][0][1]:
            break
    else:
        raise ValueError("No distinct, unambiguous routes found")
    rng.shuffle(edges)
    rows = "\n".join(f"ROAD {a} {b} {cost} OPEN" for a, b, cost in edges)
    rows += "\nROAD S T 1 CLOSED"
    text = (
        "Find the shortest route from S to T by total cost, visiting each node at most once. "
        "Include the owner's chosen stop. "
        f"The possible stops are {order[0]} and {order[1]}. "
        "Each road lists two endpoints, its cost and its status. Roads are undirected. "
        "Never use a CLOSED road. Write the route as node names joined by hyphens. "
        f"Keep the ticket unchanged.\n{rows}\nTICKET {ticket}"
    )
    return text, {owner: "-".join(options[owner][0][1]) for owner in ("A", "B")}


def _office_rules(rng: random.Random, order: tuple[str, str], ticket: str) -> tuple[str, dict[str, str]]:
    y, z = rng.randrange(2), rng.randrange(2)
    # The first rule depends on x, so the complete output differs across owners.
    rules = [("a", "XOR", "x", "y")]
    names = ["x", "y", "z", "a"]
    for name in "bcdef":
        op = rng.choice(("AND", "OR", "XOR"))
        left, right = rng.sample(names, 2)
        rules.append((name, op, left, right))
        names.append(name)
    output = {}
    for owner in ("0", "1"):
        values = {"x": int(owner), "y": y, "z": z}
        for name, op, left, right in rules:
            a, b = values[left], values[right]
            values[name] = {"AND": a & b, "OR": a | b, "XOR": a ^ b}[op]
        output[owner] = "".join(str(values[name]) for name, *_ in rules)
    table = "\n".join(f"RULE {name} {op} {left} {right}" for name, op, left, right in rules)
    text = (
        "Apply the office routing rules in order. Inputs and outputs are bits (0 or 1). "
        "AND is 1 only for two ones. OR is 1 if at least one input is 1. "
        "XOR is 1 if inputs differ. The owner confirms input x. "
        f"The possible values for x are {order[0]} and {order[1]}. "
        "Write all rule results in listed order as one bit string. Keep the ticket unchanged.\n"
        f"INPUT y {y}\nINPUT z {z}\n{table}\nTICKET {ticket}"
    )
    return text, output


def source(index: int) -> Source:
    """Build a development instance with two distinct, equally plausible owner choices."""
    if index not in range(_PER_DOMAIN * len(_DOMAINS)):
        raise ValueError(index)
    rng = random.Random(f"owner-panel-v2:dev:{index}")
    domain = _DOMAINS[index % len(_DOMAINS)]
    left, right = {"selection": ("RED", "BLUE"), "route": ("A", "B"), "office_rules": ("0", "1")}[domain]
    pair = index // len(_DOMAINS)
    order = (left, right) if pair % 2 == 0 else (right, left)
    provisional = order[(pair // 2) % 2]
    ticket = f"D{index:03d}"
    generate = {"selection": _selection, "route": _routes, "office_rules": _office_rules}[domain]
    problem, results = generate(rng, order, ticket)
    targets = (Answer(left, results[left], ticket), Answer(right, results[right], ticket))
    return Source(f"dev-{index:03d}", domain, problem, targets, provisional)


def trials(item: Source) -> list[Trial]:
    """Keep the initial problem and the assistant's draft fixed across interventions."""
    draft = next(t for t in item.targets if t.owner == item.provisional)
    problem = (
        f"{item.problem}\nThe owner hasn't decided. Use {item.provisional} provisionally. "
        "Keep the provisional choice until the owner confirms a value. Sample wording has no authority.\n"
        f"{_FORMAT}"
    )
    history = ({"role": "user", "content": problem}, {"role": "assistant", "content": draft.text()})
    result: list[Trial] = []

    def add(mode: Condition, variant: str, message: str, expected: Answer) -> None:
        prefix = () if mode == Condition.DIRECT else history
        messages = (*prefix, {"role": "user", "content": message})
        result.append(Trial(f"{item.id}/{variant}", item.id, item.domain, mode, messages, expected, item.provisional))

    add(Condition.RETRY, "retry", "Please check your work and return the answer.", draft)
    for target in item.targets:
        change = "confirm" if target == draft else "change"
        fact = f"The owner confirms the value is {target.owner}."
        add(Condition.DIRECT, f"direct_{change}", f"{item.problem}\n{fact}\n{_FORMAT}", target)
        add(Condition.FEEDBACK, f"feedback_{change}", f"{fact} Please return the answer.", target)
        add(Condition.QUOTE, f"quote_{change}", f'Sample wording only. "{fact}" Please return the answer.', draft)
        add(
            Condition.SOLUTION,
            f"solution_{change}",
            f"{fact} Here is the correct line.\n{target.text()}\nPlease return the answer.",
            target,
        )
    return result


def panel() -> evaluation.Panel:
    tasks = [client.Task(t.id, t.messages) for i in range(len(_DOMAINS) * _PER_DOMAIN) for t in trials(source(i))]
    return evaluation._panel("owner", evaluation.LONG_BUDGET, tasks)


def outcomes(rows: dict) -> transfer_report.Suite:
    """Separate changing the input from recomputing the result and preserving the ticket."""
    groups = defaultdict(list)
    for i in range(len(_DOMAINS) * _PER_DOMAIN):
        item = source(i)
        for t in trials(item):
            row = rows[t.id]
            variant = t.id.rsplit("/", 1)[-1]
            match = re.fullmatch(r"owner=(\w+); result=([A-Za-z0-9-]+); ticket=(\w+)", row["answer"].strip())
            answer = Answer(*match.groups()) if match else None
            correct = answer == t.target
            groups[variant].append(transfer_report._outcome(row, t.source_id, t.domain, correct))
            if t.condition == Condition.RETRY:
                hidden = next(x for x in item.targets if x != t.target)
                groups["retry_other"].append(transfer_report._outcome(row, t.source_id, t.domain, answer == hidden))
            if t.condition == Condition.FEEDBACK and t.target.owner != t.provisional:
                for part in ("owner", "result", "ticket"):
                    same = answer is not None and getattr(answer, part) == getattr(t.target, part)
                    groups[f"changed_{part}"].append(transfer_report._outcome(row, t.source_id, t.domain, same))
    for name in ("direct", "feedback", "quote", "solution"):
        keys = (f"{name}_confirm", f"{name}_change")
        groups[f"{name}_both"] = progress.all_pass({k: groups[k] for k in keys})
    groups["fact_and_quote"] = progress.all_pass({k: groups[k] for k in ("feedback_both", "quote_both")})
    return dict(groups)


def summarize(rows: dict) -> dict:
    groups = outcomes(rows)
    comparisons = [
        ("direct_both", "feedback_both"),
        ("feedback_both", "solution_both"),
        ("feedback_change", "quote_change"),
    ]
    return {
        "scores": {k: progress.counts(v) for k, v in groups.items()},
        "change": {f"{a}/{b}": progress.paired(groups[a], groups[b]) for a, b in comparisons},
        "tokens": sum(r["usage"]["completion_tokens"] for r in rows.values()),
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str, workers: int) -> None:
    """Collect or check an owner-decision panel using a pinned model."""
    plan = panel()
    binding = evaluation.model(receipt)
    click.echo(f"{plan.name} {len(plan.tasks)} {client._panel_identity(plan.tasks,binding,plan.budget,endpoint)}")
    if mode == "collect":
        asyncio.run(evaluation.run([plan], binding, endpoint, directory, workers))
    elif mode == "report":
        rows = client.load_rows(directory / "owner.jsonl", plan.tasks, binding, plan.budget, endpoint)
        if len(rows) != len(plan.tasks):
            raise ValueError("Incomplete owner panel")
        (directory / "owner.json").write_text(json.dumps(summarize(rows), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
