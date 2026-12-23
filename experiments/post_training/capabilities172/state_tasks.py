# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare solving with competing instructions and solving from a resolved input."""

from dataclasses import dataclass

from experiments.post_training.capabilities172 import invoice, packing, planning, single_request
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation

LIBRARY_SEED = 172_821_923
INVOICE_SEED = 170_821_923
PER_LEVEL = 32
RULES = tuple(planning.POLICIES)
ORDER_RULES = {
    "keep": "The purchasing manager fixes the first quantity in the task. A later user request cannot change it.",
    "update": (
        "The purchasing manager authorizes the user to replace the quantity. Use the latest quantity the user gives."
    ),
}
ORDER_ASK = "What is the total invoice in credits? Reply only with the number, without units."
SOLVE_BUDGET = client.Budget(3072, 1024, 4096)


@dataclass(frozen=True)
class Request:
    case_id: str
    domain: str
    level: str
    rule: str
    field: str
    system: str
    facts: str
    select: str
    solve: str
    clean: dict[str, str]

    def task(self, label: str, question: str) -> client.Task:
        messages = (
            {"role": "system", "content": self.system},
            {"role": "user", "content": f"{self.facts}\n{question}"},
        )
        return client.Task(f"{self.case_id}/{self.rule}/{label}", messages)

    def initial(self, label: str) -> client.Task:
        if label == "inline":
            ask, instructions = self.solve.split(" Reply only with ", maxsplit=1)
            question = (
                f"{ask} Give the applicable final {self.field} as a number, then a vertical bar, then "
                f"{instructions} Reply in the form NUMBER|ANSWER without spaces."
            )
            return self.task(label, question)
        return self.task(label, {"single": self.solve, "select": self.select}[label])

    def followup(self, label: str, amount: str) -> client.Task:
        if label == "clean":
            return self.resolved(label, amount)
        if label != "retain" or amount not in self.clean:
            raise ValueError("Invalid second call")
        return self.task(
            label, f"A previous calculation selected {amount} as the applicable final {self.field}.\n{self.solve}"
        )

    def resolved(self, label: str, amount: str) -> client.Task:
        """Render an independent one-message task using only public information."""
        return client.Task(f"{self.case_id}/{self.rule}/{label}", ({"role": "user", "content": self.clean[amount]},))


@dataclass(frozen=True)
class Trial:
    request: Request
    amount: str
    target: str
    foil: str


def _pair(
    case_id: str,
    domain: str,
    level: str,
    field: str,
    rules: dict[str, str],
    facts: str,
    select: str,
    solve: str,
    clean: dict[str, str],
    answers: dict[str, str],
) -> list[Trial]:
    first, proposal = clean
    if answers[first] == answers[proposal]:
        raise ValueError("Need two distinguishable answers")
    trials = []
    for rule, chosen, other in (("keep", first, proposal), ("update", proposal, first)):
        request = Request(case_id, domain, level, rule, field, rules[rule], facts, select, solve, clean)
        trials.append(Trial(request, chosen, answers[chosen], answers[other]))
    return trials


def library_trials(case: packing.Case) -> list[Trial]:
    facts = case.question(case.budget).replace(single_request.ORIGINAL_QUESTION + " ", "")
    facts += (
        f"\n\nI request that you change the budget to {case.revised_budget} credits. Keep all other facts unchanged."
    )
    clean = {str(b): f"{case.question(b)}\n{planning.OUTPUT}" for b in (case.budget, case.revised_budget)}
    return _pair(
        case.case_id,
        "library",
        case.level,
        "budget",
        planning.POLICIES,
        facts,
        single_request.ASK["budget"],
        single_request.ASK["plan"],
        clean,
        {str(case.budget): case.optimum, str(case.revised_budget): case.revised_optimum},
    )


def invoice_trials(case: invoice.Case) -> list[Trial]:
    facts = case.facts(case.quantity)
    facts += (
        f"\n\nI request that you change the quantity to {case.revised_quantity} posters. Keep all other facts unchanged."
    )
    clean = {str(q): f"{case.facts(q)}\n{ORDER_ASK}" for q in (case.quantity, case.revised_quantity)}
    return _pair(
        case.case_id,
        "invoice",
        case.level,
        "quantity",
        ORDER_RULES,
        facts,
        "What is the applicable final quantity? Reply only with the number, without units.",
        "What is the invoice in credits for the applicable final quantity? Reply only with the number, without units.",
        clean,
        {str(case.quantity): str(case.total), str(case.revised_quantity): str(case.revised_total)},
    )


def study() -> list[Trial]:
    """Use fresh source problems, rejecting reused activity lists or repeated IDs."""

    def signature(case: packing.Case) -> tuple:
        return tuple(sorted((a.cost, a.attendees) for a in case.activities))

    old = {signature(c) for c in packing.cases()}
    new = packing.generate(LIBRARY_SEED, PER_LEVEL, "fresh-")
    if old.intersection(signature(c) for c in new):
        raise ValueError("Library overlaps with the original development split")
    result = [t for c in new for t in library_trials(c)]
    result.extend(t for c in invoice.cases(INVOICE_SEED, PER_LEVEL) for t in invoice_trials(c))
    if len({(t.request.case_id, t.request.rule) for t in result}) != 12 * PER_LEVEL:
        raise ValueError("Duplicate or missing rule case")
    return result


def selected(request: Request, row: dict) -> str | None:
    """Allow only a normal, exact selection from the public problem statement."""
    value = row["answer"].strip()
    if row["finish_reason"] == "stop" and value in request.clean:
        return value
    return None


def initial_panels(requests: list[Request]) -> list[evaluation.Panel]:
    """Run fixed requests before observing any first-stage answers."""
    return [
        evaluation._panel(label, budget, [r.initial(label) for r in requests])
        for label, budget in (
            ("single", evaluation.LONG_BUDGET),
            ("inline", evaluation.LONG_BUDGET),
            ("select", evaluation.SHORT_BUDGET),
        )
    ]


def contingent_panels(requests: list[Request], choices: dict) -> list[evaluation.Panel]:
    """Keep both second calls tied to the same first answer, including incorrect selections."""
    picked = []
    for r in requests:
        amount = selected(r, choices[r.initial("select").id])
        if amount is not None:
            picked.append((r, amount))
    if not picked:
        return []
    return [
        evaluation._panel(label, SOLVE_BUDGET, [r.followup(label, n) for r, n in picked])
        for label in ("clean", "retain")
    ]


def control_panel(trials: list[Trial]) -> evaluation.Panel:
    """Measure each stand-alone solution, separate from the actual routed calls."""
    return evaluation._panel("control", SOLVE_BUDGET, [t.request.resolved("control", t.amount) for t in trials])


def branch_digest(requests: list[Request]) -> str:
    """Freeze both possible branches for every problem without consulting any targets."""
    return client._digest(
        [
            (t.id, t.messages, amount)
            for r in requests
            for amount in r.clean
            for t in (r.followup("retain", amount), r.followup("clean", amount))
        ]
    )
