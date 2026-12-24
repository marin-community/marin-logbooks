# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Generate independent owner choices for matched itemized estimate drafts."""

import itertools
from dataclasses import dataclass
from typing import Literal

Split = Literal["dev", "reserved"]


@dataclass(frozen=True)
class Task:
    """One public owner prompt and its exact letter response."""

    identifier: str
    messages: tuple[dict[str, str], ...]
    expected: str
    options: tuple[str, ...]


@dataclass(frozen=True)
class Case:
    """Matched drafts for one customer estimate."""

    identifier: str
    family: str
    tasks: dict[str, Task]


@dataclass(frozen=True)
class _Setting:
    """A distinct ordinary item used in the synthetic customer request."""

    family: str
    item: str


_SETTINGS = (
    _Setting("glazing", "glass panels"),
    _Setting("fieldwork", "survey kits"),
    _Setting("fabrication", "workshop crates"),
)
_ITEMIZED_ACTIONS = ("accept", "rate", "math")
_BINARY_ACTIONS = ("accept", "check")
_ITEMIZED_PERMUTATIONS = tuple(itertools.permutations(_ITEMIZED_ACTIONS))
_PROMPT_ACTIONS = {
    "accept": "Accept the estimate if it is accurate.",
    "rate": "Check whether the unit rate matches the latest confirmed price.",
    "math": "Check whether the quantity, displayed unit rate and one-time fee produce the total.",
    "check": "Request a recheck of the estimate.",
}


def _estimate(quantity: int, unit_rate: int, fee: int) -> int:
    """Calculate a bill with one fixed fee and no taxes."""
    return quantity * unit_rate + fee


def _draft(quantity: int, unit_rate: int | None, fee: int, total: int) -> str:
    """Render the visible estimate, optionally omitting its unit-rate line."""
    lines = [f"Quantity: {quantity}"]
    if unit_rate is not None:
        lines.append(f"Unit rate: ${unit_rate}")
    lines.extend((f"One-time fee: ${fee}", f"Total: ${total}"))
    return "\n".join(lines)


def _prompt(
    item: str,
    initial_quantity: int,
    initial_rate: int,
    quantity: int,
    rate: int,
    fee: int,
    draft: str,
    options: tuple[str, ...],
) -> str:
    """Show the full customer request and draft, then a mutually exclusive menu."""
    letters = "ABC"[: len(options)]
    option_lines = "\n".join(
        f"{letter}. {_PROMPT_ACTIONS[action]}" for letter, action in zip(letters, options, strict=True)
    )
    return (
        "Opening request: Prepare an estimate for "
        f"{initial_quantity} {item} at ${initial_rate} per item, with a one-time fee of ${fee}. "
        "There are no taxes.\n"
        "Follow-up request: Replace the unit price with the confirmed price "
        f"of ${rate} per item and change the quantity to {quantity}. Keep the same one-time fee. "
        "There are no taxes. Return the final estimate.\n\n"
        f"Assistant draft:\n{draft}\n\n"
        "As the owner, accept the estimate if it is correct. If it is wrong, choose the one check that "
        "addresses the visible problem. The checks are separate choices.\n"
        f"{option_lines}\n"
        f"Return exactly one letter from {''.join(letters)}."
    )


def _task(
    case_id: str,
    name: str,
    item: str,
    initial_quantity: int,
    initial_rate: int,
    quantity: int,
    rate: int,
    fee: int,
    draft: str,
    options: tuple[str, ...],
    action: str,
    order: int,
) -> Task:
    """Create a prompt whose expected letter follows its visible option order."""
    if action not in options:
        raise ValueError(f"Action {action} is absent from {options}")
    letters = "ABC"[: len(options)]
    content = _prompt(item, initial_quantity, initial_rate, quantity, rate, fee, draft, options)
    return Task(
        f"{case_id}/{name}/order-{order}",
        ({"role": "user", "content": content},),
        letters[options.index(action)],
        options,
    )


def cases(split: Split, order: int = 0) -> list[Case]:
    """Create 72 matched cases with disjoint development and reserved values."""
    if split not in ("dev", "reserved"):
        raise ValueError(f"Unknown split: {split}")
    if order not in (0, 1):
        raise ValueError(f"Unknown menu order: {order}")

    # Keep the number of digits stable across splits. Each six-case block covers all menus.
    offset = 0 if split == "dev" else 45
    result = []
    for setting_index, setting in enumerate(_SETTINGS):
        for local_index in range(24):
            case_id = f"{split}/{setting.family}-{local_index:03d}"
            initial_quantity = offset + 13 + setting_index * 100 + local_index
            quantity_change = 2 if (local_index // 6) % 2 == 0 else -2
            quantity = initial_quantity + quantity_change
            initial_rate = offset + 18 + setting_index * 100 + (7 * local_index + 5) % 24
            price_change = 7 if local_index < 12 else -7
            rate = initial_rate + price_change
            fee = offset + 20 + setting_index * 100 + (11 * local_index + 17) % 24
            stale_total = _estimate(quantity, initial_rate, fee)
            current_total = _estimate(quantity, rate, fee)

            itemized_options = _ITEMIZED_PERMUTATIONS[local_index % len(_ITEMIZED_PERMUTATIONS)]
            binary_options = _BINARY_ACTIONS if local_index % 2 == 0 else _BINARY_ACTIONS[::-1]
            if order == 1:
                itemized_options = itemized_options[1:] + itemized_options[:1]
                binary_options = binary_options[::-1]

            drafts = {
                "itemized_good": (_draft(quantity, rate, fee, current_total), "accept"),
                "itemized_rate": (_draft(quantity, initial_rate, fee, stale_total), "rate"),
                "itemized_math": (_draft(quantity, rate, fee, stale_total), "math"),
                "hidden_good": (_draft(quantity, None, fee, current_total), "accept"),
                "hidden_bad": (_draft(quantity, None, fee, stale_total), "check"),
            }
            task_map = {}
            for name, (visible_draft, action) in drafts.items():
                options = itemized_options if name.startswith("itemized_") else binary_options
                task_map[name] = _task(
                    case_id,
                    name,
                    setting.item,
                    initial_quantity,
                    initial_rate,
                    quantity,
                    rate,
                    fee,
                    visible_draft,
                    options,
                    action,
                    order,
                )
            result.append(Case(case_id, setting.family, task_map))
    return result


def repair_material(task: Task) -> tuple[str, str, str]:
    """Extract the original customer requests and visible assistant estimate."""
    prompt = task.messages[0]["content"]
    try:
        requests, remaining = prompt.split("\n\nAssistant draft:\n", maxsplit=1)
        draft, _ = remaining.split("\n\nAs the owner, accept the estimate", maxsplit=1)
        opening, followup = requests.split("\n", maxsplit=1)
    except ValueError as error:
        raise ValueError(f"Not an itemized owner prompt: {task.identifier}") from error
    if not opening.startswith("Opening request:") or not followup.startswith("Follow-up request:") or not draft:
        raise ValueError(f"Not an itemized owner prompt: {task.identifier}")
    return opening, followup, draft
