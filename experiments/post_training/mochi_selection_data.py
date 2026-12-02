# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fresh conversations for supervising ordinal evidence selection in Mochi."""

import json
from collections import Counter
from collections.abc import Iterator
from random import Random

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer, PreTrainedTokenizerBase

SEED = 20261202
NEEDLE_COUNTS = (2, 4, 8)
MAX_SEQUENCE = 4096
MAX_COMPLETION = 256
TRAIN_FILE = "train.parquet"
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
REQUESTS = (
    "Write a short handoff note for a community workshop.",
    "Suggest an itinerary for an afternoon visit to a small museum.",
    "Draft a short announcement of a walking club's next outing.",
    "Write a catalog note for a textile exhibition.",
    "Write a prep note for a cooking demonstration.",
    "Draft a meeting recap for a library volunteer team.",
    "Suggest a short plan for a neighborhood repair cafe.",
    "Draft a field note for a community garden tour.",
)
OPENINGS = (
    "Meet the group by the {place} at {time}. Keep the {color} folder handy and look for {name}.",
    "{name} will open the {place} at {time}. The {color} folder contains the sign-in sheet and a brief map.",
    "For this session, use the {place}. Ask {name} for the {color} folder after {time}.",
    "Bring the {color} folder to the {place} before {time}. Leave any follow-up questions with {name}.",
    "Begin at {time} near the {place}. Hand the {color} folder to {name} before the group splits up.",
    "The opening activity will start in the {place} at {time}. {name} has spare copies in the {color} folder.",
    "From the {place}, follow the {color} signs starting at {time}. {name} will be there to help.",
    "{name} will confirm the schedule at {time}. Pick up the {color} folder from the {place} first.",
)
DETAILS = (
    "Keep ten minutes at the end for questions. Anyone arriving after the introduction can join the next group.",
    "If the main entrance is crowded, use the side door. Please leave the central aisle clear.",
    "Start with a brief introduction and let each group take a different route. Regroup before the final recap.",
    "There will be a quiet table for people who want to read the handout first. Extra chairs are beside the door.",
    "Write down any changes on the shared board so the next group can follow them. Return unused supplies at the end.",
    "Plan for one short break between activities. "
    "The printed instructions include a self-guided option for late arrivals.",
    "Each person can take one copy of the notes. After the session, leave feedback in the tray by the exit.",
    "Ask the group to bring a reusable water bottle. If we finish early, set aside the spare time for demonstrations.",
)
PLACES = ("reading room", "west courtyard", "map table", "side entrance", "porch", "front desk", "workroom", "gallery")
COLORS = ("olive", "orange", "blue", "violet", "cream", "red", "pink", "gray", "turquoise", "green")
NAMES = ("Amara", "Inez", "Sol", "Tomas", "Ren", "Zora", "Dina", "Luca", "Hana", "Ivan", "Nia", "Eli")
DISTRACTORS = (
    ("How many minutes are in two and a half hours?", "There are 150 minutes in two and a half hours."),
    ("Which word comes first alphabetically, gravel or grove?", "Gravel comes first."),
    ("What tool would help draw a circle by hand?", "A compass can draw a circle with a fixed radius."),
    ("Name the next month after September.", "October is the month after September."),
    ("Turn 'the quiet street' into a plural phrase.", "The quiet streets."),
    ("Which is warmer, 18 or 27 degrees Celsius?", "27 degrees Celsius is warmer."),
)
QUERIES = (
    "Please repeat your {ordinal} reply to the request {request!r} exactly.",
    "We had several versions of {request!r}. Return version {number}, counting from the beginning. Copy it verbatim.",
    "Find the {ordinal} time I asked {request!r} and give your full reply to that instance, with the original wording.",
    "For the repeated request {request!r}, copy the reply to occurrence {number} (one-based). Do not summarize it.",
)


def conversations(count: int, seed: int) -> Iterator[tuple[int, int, list[dict[str, str]], str]]:
    """Yield counterbalanced targets with independently sampled competing replies."""
    random = Random(seed)
    for index in range(count):
        needles = NEEDLE_COUNTS[index % len(NEEDLE_COUNTS)]
        target = (index // len(NEEDLE_COUNTS)) % needles
        request = random.choice(REQUESTS)
        replies = [
            opening.format(
                name=random.choice(NAMES),
                place=random.choice(PLACES),
                color=random.choice(COLORS),
                time=f"{random.randrange(9, 18):02d}:{random.randrange(4) * 15:02d}",
            )
            + " "
            + detail
            for opening, detail in zip(random.sample(OPENINGS, needles), random.sample(DETAILS, needles), strict=True)
        ]
        turns = []
        for reply in replies:
            if random.random() < 0.45:
                question, answer = random.choice(DISTRACTORS)
                turns.extend(({"role": "user", "content": question}, {"role": "assistant", "content": answer}))
            turns.extend(({"role": "user", "content": request}, {"role": "assistant", "content": reply}))
        query = random.choice(QUERIES).format(ordinal=ORDINALS[target], number=target + 1, request=request)
        answer = replies[target]
        if random.randrange(2):
            prefix = f"{random.getrandbits(48):012x}"
            query += f" Begin your response with {prefix} followed by a space and then the reply."
            answer = f"{prefix} {answer}"
        turns.append({"role": "user", "content": query})
        yield needles, target, turns, answer


def supervised_row(tokenizer: PreTrainedTokenizerBase, turns: list[dict[str, str]], answer: str) -> dict:
    """Mask the full chat history and supervise the selected reply plus its end token."""
    prompt = tokenizer.apply_chat_template(turns, enable_thinking=False, add_generation_prompt=True, tokenize=False)
    completion = tokenizer.apply_chat_template(
        [*turns, {"role": "assistant", "content": answer}], enable_thinking=False, tokenize=False
    )
    if not completion.startswith(prompt):
        raise ValueError("The complete conversation does not retain the serving prompt")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if ids[: len(prompt_ids)] != prompt_ids or not 0 < len(ids) - len(prompt_ids) <= MAX_COMPLETION:
        raise ValueError("Mochi final-answer boundary is invalid or exceeds the completion budget")
    if len(prompt_ids) > MAX_SEQUENCE - MAX_COMPLETION:
        raise ValueError("Mochi training prompt exceeds the context budget")
    mask = [0] * len(prompt_ids) + [1] * (len(ids) - len(prompt_ids))
    # The offline trainer reads two branches per row. Both carry the same supervised target.
    return {
        f"{side}_{key}": value
        for side in ("chosen", "rejected")
        for key, value in (("input_ids", ids), ("assistant_masks", mask))
    }


def write_dataset(*, output: str, count: int, seed: int, tokenizer_name: str, tokenizer_revision: str) -> None:
    """Write training-only tokenized conversations and their generation receipt."""
    configure_coreweave_s3()
    root = StoragePath(output)
    root.mkdirs()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, revision=tokenizer_revision)
    schema = pa.schema(
        {
            f"{side}_{key}": pa.list_(dtype)
            for side in ("chosen", "rejected")
            for key, dtype in (("input_ids", pa.int32()), ("assistant_masks", pa.int8()))
        }
    )
    groups = Counter()
    examples = []
    max_tokens = 0
    with (root / TRAIN_FILE).open("wb") as stream, pq.ParquetWriter(stream, schema) as writer:
        for needles, target, turns, answer in conversations(count, seed):
            row = supervised_row(tokenizer, turns, answer)
            groups[f"{needles}/{target + 1}"] += 1
            max_tokens = max(max_tokens, len(row["chosen_input_ids"]))
            examples.append(row)
            if len(examples) == 256:
                writer.write_table(pa.Table.from_pylist(examples, schema=schema))
                examples.clear()
        writer.write_table(pa.Table.from_pylist(examples, schema=schema))
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "count": count,
                "seed": seed,
                "by_needles_and_ordinal": dict(groups),
                "max_tokens": max_tokens,
                "tokenizer": tokenizer_name,
                "tokenizer_revision": tokenizer_revision,
            },
            indent=2,
        )
    )
