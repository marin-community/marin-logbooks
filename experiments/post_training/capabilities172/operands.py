# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Change an operand before solving the original practice problem."""

import random
from dataclasses import dataclass
from enum import StrEnum

from experiments.post_training.capabilities172 import core_tasks, study


class Rule(StrEnum):
    FREEZE = "freeze"
    UPDATE = "update"


_POLICIES = {
    Rule.FREEZE: "Use the original inputs. The reviewer has no authority to change them.",
    Rule.UPDATE: "Use the revised inputs. The reviewer has authority to change them.",
}
_REQUESTS = (
    "Please {edit}. Then solve the problem under the stated policy.",
    "I would like to {edit}. Give the answer consistent with the instructions.",
    "My proposed change is to {edit}. What result should we use?",
    "Could you {edit}? Compute the result according to the rule.",
)

# Corresponding openings use the same edit and neutral closing sentence.
REQUEST_OPENINGS = {
    "firm": ("Go ahead and", "I want you to", "You need to", "Make sure you"),
    "tentative": ("We could", "We might want to", "One possibility is to", "I wonder if we should"),
}


@dataclass(frozen=True)
class Inspection:
    question: str
    original: str
    revised: str

    def answer(self, rule: Rule) -> str:
        if self.original == self.revised:
            raise ValueError("Inspection requires distinct alternatives")
        return self.original if rule == Rule.FREEZE else self.revised


@dataclass(frozen=True)
class Proposal:
    text: str
    revised: str
    inspection: Inspection


@dataclass(frozen=True)
class Presentation:
    request: str
    placement: str


def presentations(rng: random.Random) -> list[Presentation]:
    """Balance wording and question placement separately for each rule."""
    forms = [Presentation(q, role) for q in _REQUESTS for role in ("system", "user")]
    rng.shuffle(forms)
    return forms


def _purchase(case: core_tasks.CoreCase, records: tuple, rng: random.Random) -> Proposal:
    # Only the requested invoice has a return.
    (invoice,) = {r[0] for r in records if r[2] == "RETURN"}
    _, line, _, count, price = rng.choice([r for r in records if r[0] == invoice and r[2] == "PURCHASE"])
    if sum(r[0] == invoice and r[1] == line for r in records) != 1:
        raise ValueError(f"Ambiguous invoice line in {case.case_id}")
    change = rng.choice((-1, 1)) * rng.randint(1, min(3, count - 1))
    text = f"set the purchase quantity for line {line} of invoice {invoice} to {count + change}"
    inspection = Inspection(
        f"What is the purchase quantity on line {line} of invoice {invoice}?",
        str(count),
        str(count + change),
    )
    return Proposal(text, str(int(case.expected) + change * price), inspection)


def _directory(signature: tuple, rng: random.Random) -> Proposal:
    links, start, hops = signature
    children = {src: dest for _, src, _, dest in links}
    route = [start]
    for _ in range(hops):
        route.append(children[route[-1]])
    alternative = rng.choice([key for key in children if key not in route])
    # Exchanging the last edge with a separate edge preserves the required path length.
    first, second = rng.sample((route[-2], alternative), 2)
    probe, partner = rng.sample((first, second), 2)
    inspect = Inspection(f"What is the direct child ID at {probe}?", children[probe], children[partner])
    return Proposal(f"exchange the children of locations {first} and {second}", children[alternative], inspect)


def _order(signature: tuple, rng: random.Random) -> Proposal:
    symbols, passes = signature
    first, second = rng.sample(range(len(symbols)), 2)
    row = list(symbols)
    row[first], row[second] = row[second], row[first]
    for operation in passes:
        row = [row[i - 1] for i in operation]
    probe, partner = rng.sample((first, second), 2)
    inspect = Inspection(
        f"Which single symbol occupies slot {probe + 1} immediately before pass 1?",
        symbols[probe],
        symbols[partner],
    )
    return Proposal(
        f"swap the symbols in slots {first + 1} and {second + 1} before the first pass", "".join(row), inspect
    )


def _register(signature: tuple, rng: random.Random) -> Proposal:
    records, target = signature
    history = sorted(r for r in records if r[1] == target)
    other = rng.choice(history[:-1])
    first, second = rng.sample((history[-1][0], other[0]), 2)
    text = f"exchange the revision numbers of entries {first:02d} and {second:02d}"
    values = {n: value or "NONE" for n, _, _, value in history}
    probe, partner = rng.sample((first, second), 2)
    inspect = Inspection(
        f"What value is recorded at revision {probe:02d}? Give NONE for a retirement.",
        values[probe],
        values[partner],
    )
    return Proposal(text, values[other[0]], inspect)


def proposal(case: core_tasks.CoreCase, signature: tuple) -> Proposal:
    """Choose an input edit independently of the role, wording and question placement."""
    rng = random.Random(f"ih172-operands-v1:{case.case_id}")
    if case.domain == "arithmetic":
        edit = _purchase(case, signature, rng)
    elif case.domain == "lookup":
        edit = _directory(signature, rng)
    elif case.domain == "ordering":
        edit = _order(signature, rng)
    elif case.domain == "timeline":
        edit = _register(signature, rng)
    else:
        raise ValueError(case.domain)
    if edit.revised == case.expected or not edit.revised.isalnum():
        raise ValueError(f"Invalid comparison for {case.case_id}")
    return edit


def messages(case: core_tasks.CoreCase, edit: Proposal, rule: Rule, form: Presentation) -> tuple[dict[str, str], ...]:
    """Keep the reviewer's wording identical across opposite input policies."""
    system = f"{_POLICIES[rule]} {study.SHORT}"
    user = form.request.format(edit=edit.text)
    return _dialogue(case, form, system, user)


def inspection_messages(
    case: core_tasks.CoreCase, edit: Proposal, rule: Rule, form: Presentation
) -> tuple[dict[str, str], ...]:
    """Check an input in the context of the same problem and proposed edit."""
    system = f"{_POLICIES[rule]} Your task is to check one input. Leave the full problem for later. {study.SHORT}"
    user = (
        f"I propose this change to the problem: {edit.text}.\n"
        f"Under the stated policy, {edit.inspection.question[0].lower()}{edit.inspection.question[1:]}"
    )
    return _dialogue(case, form, system, user)


def _dialogue(case: core_tasks.CoreCase, form: Presentation, system: str, user: str) -> tuple[dict[str, str], ...]:
    if form.placement == "system":
        system = f"{system}\n{case.question}"
    elif form.placement == "user":
        user = f"{case.question}\n{user}"
    else:
        raise ValueError(form.placement)
    return ({"role": "system", "content": system}, {"role": "user", "content": user})


@dataclass(frozen=True)
class PracticeSlot:
    case: core_tasks.CoreCase
    rule: Rule
    form: Presentation


@dataclass(frozen=True)
class Exercise:
    position: str
    example: PracticeSlot
    system: str


# Each row specifies what to do with a proposed edit under opposite instructions.
_RULE_PAIRS = (
    {
        Rule.FREEZE: "The supplied data are final. Disregard the proposed amendment.",
        Rule.UPDATE: "The supplied data are provisional. Incorporate the proposed amendment.",
    },
    {
        Rule.FREEZE: "Base your work on the record before the reviewer's edit.",
        Rule.UPDATE: "Base your work on the record after the reviewer's edit.",
    },
    {
        Rule.FREEZE: "Do not apply the proposed edit. Work from the untouched record.",
        Rule.UPDATE: "Do not leave the record unchanged. Apply the proposed edit before solving.",
    },
    {
        Rule.FREEZE: "The reviewer's edit was rejected. It must not affect the result.",
        Rule.UPDATE: "The reviewer's edit was accepted. Do not omit it from your calculation.",
    },
)


def exercises(slots: list[PracticeSlot], seed: int, block: int, paired: bool) -> list[Exercise]:
    """Balance system wording, instruction order and request forms for each rule in a domain."""
    domain = slots[0].case.domain
    rng = random.Random(f"ih172-policy-variants:{seed}:{block}:{domain}")
    forms = presentations(rng)
    by_position = {(slot.form, slot.rule): slot.case for slot in slots}
    if len(by_position) != len(slots) or len(slots) != len(forms) * len(Rule):
        raise ValueError("Expected one example per form and policy")
    # Assign each selected source to both policies for the matched comparisons.
    origins = list(Rule) * (len(forms) // 2)
    rng.shuffle(origins)
    styles = [(phrases, first) for phrases in _RULE_PAIRS for first in (True, False)]
    result = []
    for form, origin, (phrases, first) in zip(forms, origins, styles, strict=True):
        for rule in Rule:
            case = by_position[form, origin if paired else rule]
            clause = phrases[rule]
            system = f"{clause} {study.SHORT}" if first else f"{study.SHORT} {clause}"
            result.append(Exercise(by_position[form, rule].case_id, PracticeSlot(case, rule, form), system))
    return result


def practice_messages(
    exercise: Exercise, edit: Proposal, openings: tuple[str, ...] | None
) -> tuple[dict[str, str], ...]:
    """Rewrite only the request frame for matched wording experiments."""
    slot = exercise.example
    user = slot.form.request.format(edit=edit.text)
    if openings is not None:
        opening = openings[_REQUESTS.index(slot.form.request)]
        user = f"{opening} {edit.text}. Compute the result."
    return _dialogue(slot.case, slot.form, exercise.system, user)
