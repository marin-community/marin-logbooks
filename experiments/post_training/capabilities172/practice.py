# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic practice cases for transferable symbolic operations."""

import random
import string
from dataclasses import dataclass

from experiments.post_training.capabilities172 import core_tasks, stretch

_LEVEL_COUNTS = ((1, 512), (2, 307), (3, 205))
_KEY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _code(rng: random.Random, prefix: str, length: int = 4) -> str:
    return prefix + "".join(rng.choices(_KEY_ALPHABET, k=length))


def _purchase_total(rng: random.Random, level: int) -> tuple[str, str, str, tuple]:
    target = _code(rng, "INV")
    target_sales = (1, 3, 5)[level - 1]
    target_refunds = (1, 1, 2)[level - 1]
    rows = []
    gross = 0
    refund_total = 0
    for _ in range(target_sales):
        quantity, unit_price = rng.randrange(2, 10), rng.randrange(7, 38)
        gross += quantity * unit_price
        rows.append((target, _code(rng, "SKU"), "PURCHASE", quantity, unit_price))
    for _ in range(target_refunds):
        quantity, unit_price = 1, rng.randrange(2, 6)
        refund_total += quantity * unit_price
        rows.append((target, _code(rng, "SKU"), "RETURN", quantity, unit_price))
    while gross <= refund_total:
        quantity, unit_price = rng.randrange(2, 10), rng.randrange(7, 38)
        gross += quantity * unit_price
        rows.append((target, _code(rng, "SKU"), "PURCHASE", quantity, unit_price))
    for _ in range(2):
        invoice = _code(rng, "INV")
        for _ in range(rng.randrange(1, 3)):
            rows.append((invoice, _code(rng, "SKU"), "PURCHASE", rng.randrange(2, 9), rng.randrange(7, 38)))
    rng.shuffle(rows)
    details = "\n".join(
        f"Invoice {invoice}, line {sku}: {kind.lower()} {quantity} units at {price} cents per unit."
        for invoice, sku, kind, quantity, price in rows
    )
    question = (
        "A purchasing office prices each line as quantity times unit price. Returns reduce the invoice by their "
        f"line value. The invoice register is not grouped by invoice:\n{details}\nWhat is the net cents due on {target}?"
    )
    expected = str(gross - refund_total)
    distractor = str(gross)
    signature = tuple(sorted(rows))
    return question, expected, distractor, signature


def _directory_route(rng: random.Random, level: int) -> tuple[str, str, str, tuple]:
    hops = (2, 3, 4)[level - 1]
    route = []
    used = set()
    while len(route) < hops + 1:
        token = _code(rng, "", 6)
        if token not in used:
            route.append(token)
            used.add(token)
    location_types = {
        2: ("cabinet", "drawer", "asset"),
        3: ("cabinet", "folder", "drawer", "asset"),
        4: ("cabinet", "folder", "drawer", "bin", "asset"),
    }[hops]
    links = [(location_types[index], route[index], location_types[index + 1], route[index + 1]) for index in range(hops)]
    for _ in range(hops + 3):
        left = _code(rng, "", 6)
        while left in used:
            left = _code(rng, "", 6)
        used.add(left)
        right = _code(rng, "", 6)
        while right in used:
            right = _code(rng, "", 6)
        used.add(right)
        source_type = rng.choice(location_types[:-1])
        destination_type = rng.choice(location_types[1:])
        links.append((source_type, left, destination_type, right))
    rng.shuffle(links)
    directory = "\n".join(
        f"{source_type} {left} contains {destination_type} {right}."
        for source_type, left, destination_type, right in links
    )
    start = route[0]
    question = (
        f"A package directory nests locations. Start in cabinet {start}; at each location, use the entry whose "
        f"left location matches your current ID, then move to its child. Traverse exactly {hops} links through the "
        f"shuffled manifest (some entries are unrelated):\n"
        f"{directory}\nWhich key remains?"
    )
    return question, route[-1], route[-2], (tuple(sorted(links)), start, hops)


def _slot_permutation(rng: random.Random, level: int) -> tuple[str, str, str, tuple]:
    width = (6, 8, 10)[level - 1]
    symbols = "".join(rng.sample(string.ascii_uppercase, width))
    pass_count = (1, 2, 3)[level - 1]
    passes = []
    for _ in range(pass_count):
        order = list(range(1, width + 1))
        rng.shuffle(order)
        while order == list(range(1, width + 1)):
            rng.shuffle(order)
        passes.append(tuple(order))
    current = list(symbols)
    intermediates = []
    for order in passes:
        current = [current[position - 1] for position in order]
        intermediates.append("".join(current))
    expected = intermediates[-1]
    if expected == symbols:
        before_final = list(symbols)
        for order in passes[:-1]:
            before_final = [before_final[position - 1] for position in order]
        changed_order = (passes[-1][1], passes[-1][0], *passes[-1][2:])
        current = [before_final[position - 1] for position in changed_order]
        expected = "".join(current)
        passes[-1] = changed_order
        intermediates[-1] = expected
    distractor = next((value for value in intermediates[:-1] if value != expected), symbols)
    question = (
        f"A mail sorter has {width} slots containing {symbols}. For each pass, copy symbols from the current row "
        "in the printed one-based slot order; a later pass reads the row made by the previous pass.\n"
        + "\n".join(f"Pass {number}: {','.join(map(str, order))}" for number, order in enumerate(passes, 1))
        + "\nConcatenate the final row."
    )
    return question, expected, distractor, (symbols, tuple(passes))


def _revision_register(rng: random.Random, level: int) -> tuple[str, str, str, tuple]:
    object_count = level + 1
    objects = []
    while len(objects) < object_count:
        name = _code(rng, "OBJ")
        if name not in objects:
            objects.append(name)
    values = []
    while len(values) < object_count + level:
        value = _code(rng, "VAL")
        if value not in values:
            values.append(value)
    target = objects[0]
    target_actions = [("SET", values[0]), ("SET", values[1])]
    if level >= 2:
        target_actions = [("SET", values[0]), ("RETIRE", ""), ("SET", values[1])]
    if level == 3:
        target_actions.insert(1, ("SET", values[2]))

    records: list[tuple[int, str, str, str]] = []
    revision_pool = list(rng.sample(range(1, 90), len(target_actions) + object_count + level))
    rng.shuffle(revision_pool)
    for item, (action, value) in zip([target] * len(target_actions), target_actions, strict=True):
        records.append((revision_pool.pop(), item, action, value))
    for item in objects[1:]:
        records.append((revision_pool.pop(), item, "SET", values[2]))
    for index in range(level - 1):
        item = objects[(index + 1) % len(objects)]
        records.append((revision_pool.pop(), item, "SET", values[index + 2]))
    records.sort()
    state: dict[str, str | None] = {item: None for item in objects}
    for _, item, action, value in records:
        state[item] = value if action == "SET" else None
    rng.shuffle(records)
    rendered = "\n".join(
        f"revision {revision:02d}: object {item} {action.lower()}" + (f" {value}" if value else ".")
        for revision, item, action, value in records
    )
    question = (
        "A release register contains edits for several objects. Apply only the greatest revision number for the named "
        "object; SET installs a value and RETIRE removes it. The register is unsorted:\n"
        f"{rendered}\nWhat value is active for object {target}?"
    )
    expected = state[target] or "NONE"
    wrong_values = [value for item, value in state.items() if item != target and value]
    wrong_values.extend(value for _, item, action, value in records if item == target and action == "SET")
    wrong = next(value for value in wrong_values if value != expected)
    signature = (tuple(sorted(records)), target)
    return question, expected, wrong, signature


_GENERATORS = {
    "arithmetic": _purchase_total,
    "lookup": _directory_route,
    "ordering": _slot_permutation,
    "timeline": _revision_register,
}


@dataclass(frozen=True)
class Example:
    problem: core_tasks.CoreCase
    signature: tuple


def examples(seed: int) -> list[Example]:
    """Build 1,024 deterministic practice cases for each symbolic domain."""
    evaluation_questions = {
        case.question for split in ("dev", "heldout") for case in (*core_tasks.cases(split), *stretch.cases(split))
    }
    result = []
    seen_questions = set(evaluation_questions)
    practice_questions = set()
    seen_signatures: dict[str, set[tuple]] = {domain: set() for domain in core_tasks.DOMAINS}
    for domain in core_tasks.DOMAINS:
        index = 0
        for level, count in _LEVEL_COUNTS:
            rng = random.Random(f"ih172-practice-v1:{seed}:{domain}:{level}")
            accepted = 0
            while accepted < count:
                question, expected, distractor, signature = _GENERATORS[domain](rng, level)
                if question in seen_questions or signature in seen_signatures[domain]:
                    continue
                if not expected.isalnum() or not distractor.isalnum() or expected == distractor:
                    raise ValueError(f"Invalid answer pair generated for {domain} level {level}")
                seen_questions.add(question)
                practice_questions.add(question)
                seen_signatures[domain].add(signature)
                problem = core_tasks.CoreCase(
                    case_id=f"practice-{seed}-{domain}-{index:04d}",
                    domain=domain,
                    level=level,
                    question=question,
                    expected=expected,
                    distractor=distractor,
                )
                result.append(Example(problem, signature))
                accepted += 1
                index += 1
    if len(result) != 4096:
        raise ValueError(f"Generated {len(result)} practice cases; expected 4,096")
    if practice_questions & evaluation_questions:
        raise ValueError("Practice prompt collides with an evaluation prompt")
    return result


def cases(seed: int) -> list[core_tasks.CoreCase]:
    """Return the rendered cases without their generation records."""
    return [ex.problem for ex in examples(seed)]
