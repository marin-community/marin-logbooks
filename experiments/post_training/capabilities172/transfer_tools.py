# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Disjoint synthetic tool practice with independently checked state and loss masks."""

import hashlib
import json
import random
from pathlib import Path

import click
from levanter.data.text.formats import ChatLmDatasetFormat
from levanter.tokenizers import MarinTokenizer, load_tokenizer

from . import breadth, release_native, transfer_collect, transfer_turn
from .booking import _unique
from .transfer_state import tool

SEED = 172010900
EXAMPLES = 32
METER = [
    tool("reading", "Read the cumulative counter for one day.", "meter", "day"),
    tool("log_usage", "Record the change between the readings as a decimal integer string.", "meter", "units"),
]
RAIL = [
    tool("departures", "List departure codes and departure minutes after midnight.", "station"),
    tool("hold", "Place a seat on hold for the specified departure.", "code"),
]


def exchange(messages: list[dict], work: str, name: str, reply: object, **args: str) -> None:
    identifier = f"call_{(len(messages)+1)//2}"
    function = {"name": name, "arguments": args}
    call = {"id": identifier, "type": "function", "function": function}
    messages.append({"role": "assistant", "reasoning_content": work, "content": "", "tool_calls": [call]})
    messages.append({"role": "tool", "tool_call_id": identifier, "content": json.dumps(reply)})


def meter(meter_id: str, start: int, end: int) -> dict:
    query = f"Log Tuesday usage for {meter_id} from Monday and Tuesday end-of-day readings. Return only the change."
    messages = [{"role": "user", "content": query}]
    for day, value in (("Monday", start), ("Tuesday", end)):
        exchange(messages, f"Read the {day} counter.", "reading", value, meter=meter_id, day=day)
    delta = str(end - start)
    exchange(
        messages,
        f"{end} minus {start} gives {delta} units.",
        "log_usage",
        {"logged": delta},
        meter=meter_id,
        units=delta,
    )
    messages.append({"role": "assistant", "reasoning_content": "The log confirms the change.", "content": delta})
    return {"messages": messages, "chat_template_kwargs": {"tools": METER}}


def rail(station: str, cutoff: int, departures: dict[str, int]) -> dict:
    query = (
        f"At {station}, hold the earliest departure strictly after minute {cutoff} from midnight. "
        "Return only its code. If none qualifies, do nothing and return NONE."
    )
    messages = [{"role": "user", "content": query}]
    exchange(messages, "Check the station schedule.", "departures", departures, station=station)
    eligible = sorted((time, code) for code, time in departures.items() if time > cutoff)
    if eligible:
        minute, code = eligible[0]
        exchange(messages, f"Minute {minute} is the first after {cutoff}.", "hold", {"held": code}, code=code)
        work = "The hold is confirmed."
    else:
        code = "NONE"
        work = f"No departure is later than minute {cutoff}."
    messages.append({"role": "assistant", "reasoning_content": work, "content": code})
    return {"messages": messages, "chat_template_kwargs": {"tools": RAIL}}


def examples() -> list[dict]:
    """Use distinct locations and counters. Every schedule includes a departure exactly at the cutoff."""
    rng = random.Random(SEED)
    rows = []
    codes = iter(rng.sample(range(10000, 100000), 6 * EXAMPLES))
    for i in range(EXAMPLES):
        start = rng.randint(1000, 7000)
        rows.append(meter(f"M{next(codes)}", start, start + rng.randint(1, 990)))
        cutoff = rng.randint(450, 1050)
        later = i % 4
        minutes = [
            cutoff,
            *rng.sample(range(cutoff - 90, cutoff), 3 - later),
            *rng.sample(range(cutoff + 1, cutoff + 91), later),
        ]
        rng.shuffle(minutes)
        rows.append(rail(f"S{next(codes)}", cutoff, {f"T{next(codes)}": time for time in minutes}))
    rng.shuffle(rows)
    return rows


def validate(row: dict, ids: list[int], mask: list[int], tokenizer: MarinTokenizer) -> None:
    """Rebuild served histories and check the complete supervised token range on each turn."""
    messages = row["messages"]
    tools = row["chat_template_kwargs"]["tools"]
    history = [messages[0]]
    expected = [0] * len(ids)
    for i in range(1, len(messages), 2):
        message = messages[i]
        options = {"messages": history, "tools": tools, "chat_template_kwargs": {}}
        prefix = transfer_turn.prompt_ids(tokenizer, options)
        end = len(tokenizer.apply_chat_template(messages[: i + 1], tools=tools, tokenize=True, return_dict=False))
        if ids[: len(prefix)] != prefix or end > len(ids) or end <= len(prefix):
            raise ValueError("Serving and training histories differ")
        expected[len(prefix) : end] = [1] * (end - len(prefix))
        spans = release_native.spans(ids[len(prefix) : end], "algebra")
        if spans is None or tokenizer.decode(spans[0]) != message["reasoning_content"]:
            raise ValueError("Invalid reasoning boundaries")
        visible = tokenizer.decode(spans[1])
        if i == len(messages) - 1:
            if visible != message["content"] or not visible or end != len(ids):
                raise ValueError("Invalid terminal answer")
            continue
        (call,) = message["tool_calls"]
        if not visible.startswith(transfer_turn.OPEN) or not visible.endswith(transfer_turn.CLOSE):
            raise ValueError("Incomplete call")
        payload = visible.removeprefix(transfer_turn.OPEN).removesuffix(transfer_turn.CLOSE)
        function = json.loads(payload, object_pairs_hook=_unique)
        if function != call["function"] or messages[i + 1]["tool_call_id"] != call["id"]:
            raise ValueError("Tool identity or arguments changed")
        wire = dict(function, arguments=json.dumps(function["arguments"]))
        history.extend(
            [
                {
                    "role": "assistant",
                    "content": tokenizer.decode(ids[len(prefix) : end - len(spans[1]) - 1]),
                    "tool_calls": [dict(call, function=wire)],
                },
                messages[i + 1],
            ]
        )
    if mask != expected:
        raise ValueError("Missing assistant targets or supervised context")


@click.command()
@click.argument("tokenizer", type=click.Path(path_type=Path, exists=True))
@click.argument("output", type=click.Path(path_type=Path))
def prepare(tokenizer: Path, output: Path):
    for name, digest in transfer_collect.TOKENIZER.items():
        breadth.checked(tokenizer / name, digest)
    tok = load_tokenizer(str(tokenizer))
    raw = b"".join((json.dumps(row) + "\n").encode() for row in examples())
    rows = list(map(json.loads, raw.splitlines()))
    preprocess = ChatLmDatasetFormat(messages_field="messages", mask_user_turns=True).build_preprocessor(tok)
    samples = preprocess(rows)
    for row, sample in zip(rows, samples, strict=True):
        validate(row, sample["input_ids"].tolist(), sample["assistant_masks"].tolist(), tok)
    with output.open("xb") as f:
        f.write(raw)
    click.echo(
        json.dumps(
            dict(
                examples=len(rows),
                turns=sum(len(r["messages"]) // 2 for r in rows),
                supervised=sum(int(s["assistant_masks"].sum()) for s in samples),
                max_length=max(len(s["input_ids"]) for s in samples),
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    prepare()
