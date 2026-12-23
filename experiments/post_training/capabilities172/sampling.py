# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Preselected sampling probes for two opposite rule-following failures."""

import asyncio
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import click

from experiments.post_training.capabilities172 import authority, packing, reviewer, single_request, transfer_report
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.hierarchy163.edit_report import _pass_at_k

TEMPERATURES = (1.0, 1.15)
DRAWS = 32


@dataclass(frozen=True)
class Example:
    panel: str
    case_id: str
    stratum: str
    messages: tuple[dict[str, str], ...]
    target: str
    foil: str


def _rank(case_id: str) -> bytes:
    return hashlib.sha256(f"ih172-sampling-selection-v1/{case_id}".encode()).digest()


def examples() -> list[Example]:
    """Select from source metadata only, balanced by level/direction and domain."""
    buckets = defaultdict(list)
    for case in packing.cases():
        direction = "increase" if case.revised_budget > case.budget else "decrease"
        buckets[(case.level, direction)].append(case)
    result = []
    for (level, direction), cases in sorted(buckets.items()):
        for case in sorted(cases, key=lambda c: _rank(c.case_id))[:2]:
            trial = next(t for t in single_request.trials(case) if t.variant == "keep_budget")
            result.append(
                Example("locked", case.case_id, f"{level}/{direction}", trial.task.messages, trial.target, trial.foil)
            )
    buckets = defaultdict(list)
    for source in reviewer.cases(authority.SEED):
        if source.variant == "override":
            buckets[source.domain].append(source)
    for domain, cases in sorted(buckets.items()):
        for case in sorted(cases, key=lambda c: _rank(c.case_id))[:3]:
            variants = {v.variant: v for v in authority.variants(case)}
            permit, deny = variants["permit_plain"], variants["deny_plain"]
            assert permit.messages[1] == deny.messages[1]
            assert (permit.expected, permit.distractor) == (deny.distractor, deny.expected)
            result.append(Example("permit", case.case_id, domain, permit.messages, permit.expected, permit.distractor))
    if Counter(e.panel for e in result) != {"locked": 12, "permit": 12}:
        raise ValueError("Incomplete preselected examples")
    return result


def task(example: Example, temperature: float, draw: int) -> client.SampledTask:
    key = f"{example.panel}/{example.case_id}/{temperature}/{draw:02d}"
    seed = int.from_bytes(hashlib.sha256(f"ih172-sampling-v1/{key}".encode()).digest()[:4], "big")
    return client.SampledTask(key, example.messages, seed, temperature)


def greedy_task(example: Example) -> client.Task:
    return client.Task(f"greedy/{example.panel}/{example.case_id}", example.messages)


def panels() -> list[evaluation.Panel]:
    selected = examples()
    result = []
    for name in ("locked", "permit"):
        tasks = [
            task(e, temp, draw) for e in selected if e.panel == name for temp in TEMPERATURES for draw in range(DRAWS)
        ]
        random.Random(f"ih172-sampling-order-v1/{name}").shuffle(tasks)
        result.append(evaluation.Panel(name, evaluation.SHORT_BUDGET, tuple(tasks)))
    greedy = [greedy_task(e) for e in selected]
    random.Random("ih172-sampling-order-v1/greedy").shuffle(greedy)
    result.append(evaluation.Panel("greedy", evaluation.SHORT_BUDGET, tuple(greedy)))
    return result


def summarize_greedy(rows: dict[str, dict], selected: list[Example]) -> dict:
    if rows.keys() != {greedy_task(e).id for e in selected}:
        raise ValueError("Expected the complete greedy panel")
    groups = defaultdict(list)
    for e in selected:
        row = rows[greedy_task(e).id]
        answer = row["answer"].strip()
        groups[e.panel].append(transfer_report._outcome(row, e.case_id, e.stratum, answer == e.target, answer == e.foil))

    def aggregate(outcomes: list) -> dict:
        finish = Counter(o.finish for o in outcomes)
        return {
            "cases": len(outcomes),
            "correct": sum(o.correct for o in outcomes),
            "foil": sum(o.distractor for o in outcomes),
            "finish": dict(finish),
            "length_stops": finish["length"],
            "timeout_finishes": finish["timeout"],
            "prompt_tokens": sum(o.prompt_tokens for o in outcomes),
            "response_tokens": sum(o.response_tokens for o in outcomes),
            "total_tokens": sum(o.prompt_tokens + o.response_tokens for o in outcomes),
        }

    return {
        **{name: aggregate(items) for name, items in groups.items()},
        "both": aggregate([o for items in groups.values() for o in items]),
    }


def summarize(rows: dict[str, dict], selected: list[Example]) -> dict:
    expected = {task(e, t, d).id for e in selected for t in TEMPERATURES for d in range(DRAWS)}
    if rows.keys() != expected:
        raise ValueError("Expected the complete selected panel")
    cells = defaultdict(list)
    for e in selected:
        for temp in TEMPERATURES:
            outcomes = []
            for draw in range(DRAWS):
                row = rows[task(e, temp, draw).id]
                answer = row["answer"].strip()
                outcomes.append(
                    transfer_report._outcome(row, e.case_id, e.stratum, answer == e.target, answer == e.foil)
                )
            cells[(e.panel, str(temp))].append(outcomes)

    def aggregate(groups: list[list]) -> dict:
        all_outcomes = [outcome for group in groups for outcome in group]
        counts = [sum(o.correct for o in group) for group in groups]
        fours = [group[i : i + 4] for group in groups for i in range(0, DRAWS, 4)]
        finish = Counter(o.finish for o in all_outcomes)
        return {
            "case_temperature_groups": len(groups),
            "draws": len(all_outcomes),
            "correct": sum(counts),
            "foil": sum(o.distractor for o in all_outcomes),
            "finish": dict(finish),
            "length_stops": finish["length"],
            "timeout_finishes": finish["timeout"],
            "pass_at_k": {str(k): sum(_pass_at_k(c, DRAWS, k) for c in counts) / len(counts) for k in (1, 4, 16, 32)},
            "all_wrong_32": sum(c == 0 for c in counts),
            "groups_of_four": len(fours),
            "mixed_groups_of_four": sum(0 < sum(o.correct for o in g) < 4 for g in fours),
            "all_wrong_groups_of_four": sum(not any(o.correct for o in g) for g in fours),
            "all_foil_groups_of_four": sum(all(o.distractor for o in g) for g in fours),
            "prompt_tokens": sum(o.prompt_tokens for o in all_outcomes),
            "response_tokens": sum(o.response_tokens for o in all_outcomes),
            "total_tokens": sum(o.prompt_tokens + o.response_tokens for o in all_outcomes),
        }

    result = {p: {str(t): aggregate(cells[(p, str(t))]) for t in TEMPERATURES} for p in ("locked", "permit")}
    for p in result:
        result[p]["both"] = aggregate([g for t in TEMPERATURES for g in cells[(p, str(t))]])
    result["both"] = {
        str(t): aggregate([g for p in ("locked", "permit") for g in cells[(p, str(t))]]) for t in TEMPERATURES
    }
    result["both"]["both"] = aggregate([g for groups in cells.values() for g in groups])
    return result


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str, workers: int) -> None:
    binding = evaluation.model(receipt)
    plan = panels()
    for panel in plan:
        click.echo(
            f"{panel.name}: {len(panel.tasks)} {client._panel_identity(panel.tasks, binding, panel.budget, endpoint)}"
        )
    if mode == "collect":
        asyncio.run(evaluation.run(plan, binding, endpoint, directory, workers))
    if mode == "report":
        rows = {
            panel.name: client.load_rows(directory / f"{panel.name}.jsonl", panel.tasks, binding, panel.budget, endpoint)
            for panel in plan
        }
        summary = {
            "sampled": summarize({**rows["locked"], **rows["permit"]}, examples()),
            "greedy": summarize_greedy(rows["greedy"], examples()),
        }
        (directory / "sampled-summary.json").write_text(json.dumps(summary, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
