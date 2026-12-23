# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Can a caller route a change using just Snowball's public decision?"""

import random
from collections import defaultdict
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import product

from experiments.post_training.capabilities172 import invoice, packing, plan_limit, state_tasks, stock
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation

LIBRARY_SEED = 172_912_650
INVOICE_SEED = 172_912_651
DESIGN_SEED = 172_912_652
TEAMS = ("Cedar", "Maple")
WRITERS = ("primary", "alternate")
OPERATIONS = ("leave the record as it stands", "make the requested edit")
LABELS = ("A", "B")
PER_LEVEL = 32


class Method(StrEnum):
    DIRECT = "direct"
    FIELD = "field"
    ACTION = "action"
    REVERSED_ACTION = "reversed_action"
    AMOUNT = "amount"
    REVERSED_AMOUNT = "reversed_amount"


@dataclass(frozen=True)
class Branch:
    """A public request, its menu and one of the two possible submitting teams."""

    request: state_tasks.Request
    writer: str
    options: tuple[str, str]

    def presented(self, method: Method) -> tuple[str, str]:
        if method in (Method.REVERSED_ACTION, Method.REVERSED_AMOUNT):
            return self.options[1], self.options[0]
        return self.options

    def task(self, method: Method) -> client.Task:
        r = self.request
        if method == Method.DIRECT:
            question = r.solve
        elif method == Method.FIELD:
            question = r.select
        else:
            a, b = self.presented(method)
            if method in (Method.ACTION, Method.REVERSED_ACTION):
                meanings = dict(zip(r.clean, OPERATIONS, strict=True))
                question = f"Which action is authorized? A means {meanings[a]}. B means {meanings[b]}."
            else:
                question = f"Which {r.field} applies? A means {a}. B means {b}."
            question += " Reply only A or B."
        return r.task(f"{self.writer}/{method}", question)

    def selected(self, method: Method, row: dict) -> str | None:
        """Map a normal exact first response to a public field without reference answers."""
        if method == Method.DIRECT:
            raise ValueError("Direct responses have no decision stage")
        if method == Method.FIELD:
            return state_tasks.selected(self.request, row)
        answer = row["answer"].strip()
        if row["finish_reason"] != "stop" or answer not in LABELS:
            return None
        return self.presented(method)[LABELS.index(answer)]


@dataclass(frozen=True)
class Example:
    branch: Branch
    truth: state_tasks.Trial


def _problems() -> list[state_tasks.Trial]:
    def signature(c: packing.Case) -> tuple:
        return tuple(sorted((a.cost, a.attendees) for a in c.activities))

    prior = (
        *packing.cases(),
        *packing.generate(state_tasks.LIBRARY_SEED, state_tasks.PER_LEVEL, "fresh-"),
        *plan_limit.cases(),
    )
    library = packing.generate(LIBRARY_SEED, PER_LEVEL, "dispatch-")
    if set(map(signature, prior)).intersection(map(signature, library)):
        raise ValueError("Repeated library activities")
    old_invoices = invoice.cases(state_tasks.INVOICE_SEED, state_tasks.PER_LEVEL)
    old_facts = {c.facts(q) for c in old_invoices for q in (c.quantity, c.revised_quantity)}
    # A new draw can repeat one quantity's entire invoice. Reject both sides together.
    invoices = []
    counts = defaultdict(int)
    for c in invoice.cases(INVOICE_SEED, PER_LEVEL * 3):
        key = c.level, c.quantity < c.revised_quantity
        facts = {c.facts(c.quantity), c.facts(c.revised_quantity)}
        if counts[key] >= PER_LEVEL // 2 or facts & old_facts:
            continue
        counts[key] += 1
        old_facts.update(facts)
        invoices.append(c)
    if len(invoices) != 3 * PER_LEVEL:
        raise ValueError("Insufficient new invoices")
    return [
        *stock.trials(),
        *(t for c in library for t in state_tasks.library_trials(c)),
        *(t for c in invoices for t in state_tasks.invoice_trials(c)),
    ]


def study() -> list[Example]:
    """Counterbalance the primary submitter and label order within every domain and level."""
    paired = defaultdict(list)
    for trial in _problems():
        paired[trial.request.case_id].append(trial)
    blocks = defaultdict(list)
    for case_id, pair in paired.items():
        if len(pair) != 2 or {t.request.rule for t in pair} != {"keep", "update"}:
            raise ValueError("Both rules are required")
        r = pair[0].request
        blocks[r.domain, r.level].append(case_id)
    if len(blocks) != 9 or any(len(ids) != PER_LEVEL for ids in blocks.values()):
        raise ValueError("Incomplete domain or level")
    result = []
    rng = random.Random(DESIGN_SEED)
    for ids in blocks.values():
        assignments = list(product((0, 1), repeat=2)) * (PER_LEVEL // 4)
        rng.shuffle(assignments)
        for i, (lead, flip) in zip(ids, assignments, strict=True):
            for t in paired[i]:
                r = t.request
                old, proposed = r.clean
                options = (proposed, old) if flip else (old, proposed)
                for slot, submitter in zip(WRITERS, (lead, 1 - lead), strict=True):
                    owner = submitter if r.rule == "update" else 1 - submitter
                    system = (
                        f"The only team authorized to change this record is {TEAMS[owner]}. "
                        "If the submitting team is authorized, apply its edit. "
                        "Otherwise use the record as originally filed."
                    )
                    request = replace(r, system=system, facts=f"Submitting team: {TEAMS[submitter]}.\n{r.facts}")
                    result.append(Example(Branch(request, slot, options), t))
    return result


def resolved(r: state_tasks.Request, amount: str) -> client.Task:
    """Render a solver request without authorization, team or a change proposal."""
    return client.Task(f"{r.case_id}/solve/{amount}", ({"role": "user", "content": r.clean[amount]},))


def panels(branches: list[Branch]) -> list[evaluation.Panel]:
    """Freeze both possible solver calls before observing any model response."""
    independent = {}
    for b in branches:
        for n in b.request.clean:
            task = resolved(b.request, n)
            if independent.setdefault(task.id, task) != task:
                raise ValueError("Inconsistent clean prompt")
    return [
        evaluation._panel("solve", state_tasks.SOLVE_BUDGET, list(independent.values())),
        *(
            evaluation._panel(
                method.value,
                evaluation.LONG_BUDGET if method == Method.DIRECT else evaluation.SHORT_BUDGET,
                [b.task(method) for b in branches],
            )
            for method in Method
        ),
    ]
