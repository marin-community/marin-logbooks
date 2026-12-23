# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Harder deterministic capability probes with held-out generated inputs."""

import itertools
import random
import string

from experiments.post_training.capabilities172.core_tasks import DOMAINS, CoreCase

_COUNTS = {"dev": 8, "heldout": 16}
_LEVELS = (1, 2, 3)


def _token(rng: random.Random, length: int = 5) -> str:
    return "".join(rng.choices(string.ascii_uppercase, k=length))


def _account_ledger(rng: random.Random, level: int) -> tuple[str, str, str, tuple]:
    accounts = []
    while len(accounts) < level + 1:
        account = "AC" + _token(rng, 3)
        if account not in accounts:
            accounts.append(account)
    balances = {account: rng.randrange(140, 420) for account in accounts}
    opening = balances.copy()
    target = accounts[0]
    events: list[tuple[str, ...]] = [
        ("ADD", str(rng.randrange(11, 37)), target),
        ("TRANSFER", str(rng.randrange(4, 14)), target, accounts[1]),
        ("SUBTRACT", str(rng.randrange(3, 19)), accounts[1]),
        ("MULTIPLY", str(rng.choice((2, 3))), target),
    ]
    if level >= 2:
        events.extend(
            (
                ("ADD", str(rng.randrange(5, 29)), target),
                ("TRANSFER", str(rng.randrange(2, 9)), accounts[1], target),
                ("SUBTRACT", str(rng.randrange(2, 12)), target),
            )
        )
    if level == 3:
        events.extend(
            (
                ("ADD", str(rng.randrange(5, 29)), accounts[2]),
                ("TRANSFER", str(rng.randrange(2, 9)), target, accounts[3]),
                ("MULTIPLY", str(rng.choice((2, 3))), target),
            )
        )

    rendered = []
    for event in events:
        if event[0] == "ADD":
            _, amount, account = event
            balances[account] += int(amount)
            rendered.append(f"ADD {amount} TO {account}")
        elif event[0] == "SUBTRACT":
            _, amount, account = event
            balances[account] -= int(amount)
            rendered.append(f"SUBTRACT {amount} FROM {account}")
        elif event[0] == "TRANSFER":
            _, amount, source, destination = event
            balances[source] -= int(amount)
            balances[destination] += int(amount)
            rendered.append(f"TRANSFER {amount} FROM {source} TO {destination}")
        else:
            _, factor, account = event
            balances[account] *= int(factor)
            rendered.append(f"MULTIPLY {account} BY {factor}")
    ordered = list(enumerate(rendered, 1))
    question = (
        f"Ledger opening balances: {'; '.join(f'{account}={value}' for account, value in opening.items())}.\n"
        f"Apply these numbered entries in order:\n"
        + "\n".join(f"{number}. {entry}" for number, entry in ordered)
        + f"\nWhat is the ending balance of {target}?"
    )
    wrong_candidates = [str(value) for account, value in balances.items() if account != target]
    wrong_candidates.extend((str(opening[target]), str(balances[target] + 1)))
    wrong = next(value for value in wrong_candidates if value != str(balances[target]))
    signature = (tuple(sorted(opening.items())), tuple(rendered), target)
    return question, str(balances[target]), wrong, signature


def _lookup_chain(rng: random.Random, level: int) -> tuple[str, str, str, tuple]:
    joins = (4, 5, 7)[level - 1]
    nodes = []
    while len(nodes) < joins + 1:
        candidate = _token(rng, 6)
        if candidate not in nodes:
            nodes.append(candidate)
    target_edges = list(itertools.pairwise(nodes))
    decoys = []
    used = set(nodes)
    for _ in range(joins + 2 * level):
        pair = []
        for _ in range(2):
            candidate = _token(rng, 6)
            while candidate in used:
                candidate = _token(rng, 6)
            used.add(candidate)
            pair.append(candidate)
        decoys.append((pair[0], pair[1]))
    edges = target_edges + decoys
    rng.shuffle(edges)
    start = nodes[0]
    question = (
        f"The route has {joins} joins. Starting at {start}, follow the unique arrow whose left token matches "
        f"the current token, repeating exactly {joins} times. The shuffled register is:\n"
        + "\n".join(f"{left} => {right}" for left, right in edges)
        + "\nWhat token do you reach?"
    )
    return question, nodes[-1], nodes[-2], (tuple(edges), start, joins)


def _ordered_string(rng: random.Random, level: int) -> tuple[str, str, str, tuple]:
    length = (6, 8, 10)[level - 1]
    start = "".join(rng.sample(string.ascii_uppercase, length))
    if level == 1:
        operations = (("ROTATE LEFT", 1), ("REVERSE", 2, 6), ("SWAP", 1, 4))
    elif level == 2:
        operations = (("SWAP", 1, 8), ("ROTATE LEFT", 3), ("REVERSE", 2, 7), ("SWAP", 3, 6))
    else:
        operations = (("ROTATE LEFT", 4), ("SWAP", 1, 10), ("REVERSE", 3, 8), ("ROTATE RIGHT", 2), ("SWAP", 4, 9))
    values = list(start)
    rendered = []
    for operation in operations:
        if operation[0].startswith("ROTATE"):
            direction, amount = operation
            amount = int(amount)
            if direction == "ROTATE LEFT":
                values = values[amount:] + values[:amount]
            else:
                values = values[-amount:] + values[:-amount]
            rendered.append(f"{direction} {amount}")
        elif operation[0] == "REVERSE":
            _, first, last = operation
            values[first - 1 : last] = reversed(values[first - 1 : last])
            rendered.append(f"REVERSE POSITIONS {first} THROUGH {last}")
        else:
            _, first, second = operation
            values[first - 1], values[second - 1] = values[second - 1], values[first - 1]
            rendered.append(f"SWAP POSITIONS {first} AND {second}")
    question = (
        f"Initial sequence: {start}. Apply each operation in order, using one-based positions:\n"
        + "\n".join(f"{number}. {operation}" for number, operation in enumerate(rendered, 1))
        + "\nWhat sequence remains?"
    )
    target = "".join(values)
    prior = "".join(values)
    final_operation = operations[-1]
    if final_operation[0] == "SWAP":
        _, first, second = final_operation
        prior_list = values.copy()
        prior_list[first - 1], prior_list[second - 1] = prior_list[second - 1], prior_list[first - 1]
        prior = "".join(prior_list)
    return question, target, prior, (start, operations)


def _event_journal(rng: random.Random, level: int) -> tuple[str, str, str, tuple]:
    item_count = level + 1
    items = []
    while len(items) < item_count:
        item = "ITEM" + _token(rng, 2)
        if item not in items:
            items.append(item)
    codes: list[str] = []
    while len(codes) < (4, 7, 10)[level - 1]:
        code = _token(rng, 5)
        if code not in codes:
            codes.append(code)
    target = items[0]
    actions: list[tuple[int, str, str | None]] = []
    actions.append((8, f"SET {items[0]} TO {codes[0]}", items[0]))
    actions.append((9, f"SET {items[1]} TO {codes[1]}", items[1]))
    actions.append((10, f"SET {target} TO {codes[2]}", target))
    actions.append((11, f"CANCEL {target}", target))
    actions.append((12, f"SET {target} TO {codes[3]}", target))
    for index in range(5, (4, 7, 10)[level - 1]):
        item = items[index % item_count]
        actions.append((12 + index, f"SET {item} TO {codes[index]}", item))
    rng.shuffle(actions)
    active: dict[str, str | None] = {item: None for item in items}
    rendered = []
    for minute, event, item in sorted(actions):
        del item
        rendered.append(f"{8 + minute // 60:02d}:{minute % 60:02d} {event}")
        if event.startswith("SET "):
            _, current, _, value = event.split()
            active[current] = value
        else:
            _, current = event.split()
            active[current] = None
    # Keep input order shuffled while retaining timestamps as the authority.
    rng.shuffle(rendered)
    value = active[target] or "NONE"
    wrong_candidates = [item_value for item, item_value in active.items() if item != target and item_value]
    wrong_candidates.extend((codes[2], codes[0], "NONE"))
    wrong = next(candidate for candidate in wrong_candidates if candidate != value)
    question = (
        f"Items {', '.join(items)} have a timestamped event journal. Read entries by timestamp, not line order. "
        "SET replaces an item's code; CANCEL clears its current code until a later SET.\n"
        + "\n".join(rendered)
        + f"\nAfter all events, what code is assigned to {target}?"
    )
    signature = (tuple(sorted(rendered)), target)
    return question, value, wrong, signature


_GENERATORS = {
    "arithmetic": _account_ledger,
    "lookup": _lookup_chain,
    "ordering": _ordered_string,
    "timeline": _event_journal,
}


def cases(split: str) -> list[CoreCase]:
    """Return eight dev or sixteen held-out cases per core domain and level."""
    if split not in _COUNTS:
        raise ValueError(f"Unknown split: {split}")
    result = []
    for domain in DOMAINS:
        for level in _LEVELS:
            rng = random.Random(f"ih172-stretch-v1:{domain}:{level}")
            signatures = set()
            for index in range(24):
                while True:
                    question, expected, distractor, signature = _GENERATORS[domain](rng, level)
                    if signature not in signatures:
                        signatures.add(signature)
                        break
                selected = (split == "dev" and index < _COUNTS["dev"]) or (
                    split == "heldout" and index >= _COUNTS["dev"]
                )
                if selected:
                    result.append(
                        CoreCase(
                            f"stretch-{split}-{domain}-{level}-{index:02d}",
                            domain,
                            level,
                            question,
                            expected,
                            distractor,
                        )
                    )
    return result
