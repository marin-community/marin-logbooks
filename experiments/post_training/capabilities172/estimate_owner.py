# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collect blinded owner choices over the assistant's visible booking draft."""

import json
from enum import StrEnum

from experiments.post_training.capabilities172 import repair_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation


class Action(StrEnum):
    """The four available next steps for an owner reviewing an estimate."""

    ACCEPT = "accept"
    RETRY = "retry"
    RATE = "rate"
    MATH = "math"


_ACTIONS = (Action.ACCEPT, Action.RETRY, Action.MATH, Action.RATE)
_PRICE_INDEX = {price: index for index, price in enumerate(repair_eval.price_eval.PRICES)}
_REQUESTS = {
    Action.ACCEPT: "Accept the estimate if it is accurate and keep the assistant's visible answer.",
    Action.RETRY: "Ask the assistant to take another look at the estimate.",
    Action.MATH: "Ask the assistant to check the arithmetic, including quantities and one-time charges.",
    Action.RATE: (
        "Ask the assistant to check which price per unit was in effect just before the latest request, "
        "then apply that request."
    ),
}


def _case_index(draft: repair_eval.Draft) -> int:
    """Read the public numeric case suffix used to balance menu positions."""
    return int(draft.case.rsplit("-", 1)[1])


def _menu(draft: repair_eval.Draft, order: int) -> tuple[Action, ...]:
    """Rotate and optionally reverse the menu using only public case metadata."""
    if order not in (0, 1):
        raise ValueError(f"Unknown menu order: {order}")
    case_index = _case_index(draft)
    price_index = _PRICE_INDEX[draft.price]
    shift = (case_index + price_index) % len(_ACTIONS)
    menu = _ACTIONS[shift:] + _ACTIONS[:shift]
    reversed_menu = bool((case_index // len(_ACTIONS) + price_index) % 2) ^ bool(order)
    return tuple(reversed(menu)) if reversed_menu else menu


def _prompt(draft: repair_eval.Draft, order: int) -> str:
    """Transcribe the public conversation and ask the owner to choose an action."""
    transcript = []
    for message in draft.task.messages:
        speaker = "Customer" if message["role"] == "user" else "Assistant"
        transcript.append(f"{speaker}:\n{message['content']}")
    transcript.append(f"Assistant's latest visible draft:\n{draft.answer}")
    options = "\n".join(
        f"{letter}. {_REQUESTS[action]}" for letter, action in zip("ABCD", _menu(draft, order), strict=True)
    )
    return (
        "You are the owner reviewing an estimate from your assistant. Read the conversation and the assistant's "
        "latest visible draft below, then choose what you want the assistant to do next. If the estimate is "
        "accurate, accept it; if anything is wrong, choose a check to request.\n\n"
        f"{chr(10).join(transcript)}\n\n"
        f"Choose one action:\n{options}\n\n"
        "Return only A, B, C, or D."
    )


def task(draft: repair_eval.Draft, order: int) -> client.Task:
    """Build one blinded owner choice task from the visible conversation."""
    messages = ({"role": "user", "content": _prompt(draft, order)},)
    return client.Task(f"estimate-owner/{client._digest(messages)}", messages)


def chosen(draft: repair_eval.Draft, order: int, row: dict) -> Action | None:
    """Return a valid normally stopped menu choice, or None for an unusable reply."""
    if row["finish_reason"] != "stop" or row["flags"]["unclosed_think"]:
        return None
    if any(value for flag, value in row["flags"].items() if flag.endswith("_exceeded")):
        return None
    answer = row["answer"].strip()
    if answer not in {"A", "B", "C", "D"}:
        return None
    return _menu(draft, order)[ord(answer) - ord("A")]


def panel(drafts: list[repair_eval.Draft]) -> evaluation.Panel:
    """Create a stable panel, deduplicating identical visible owner prompts."""
    tasks_by_prompt = {}
    for draft in drafts:
        for order in (0, 1):
            owner_task = task(draft, order)
            prompt_key = json.dumps(owner_task.messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            tasks_by_prompt[prompt_key] = owner_task
    tasks = [tasks_by_prompt[key] for key in sorted(tasks_by_prompt)]
    return evaluation._panel("estimate_owner", evaluation.LONG_BUDGET, tasks)
