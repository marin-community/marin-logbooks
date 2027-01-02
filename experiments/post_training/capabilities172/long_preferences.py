# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extend the preference comparison to training questions with longer alternatives."""

import hashlib
import json
import random
from collections import defaultdict
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.capabilities172 import compact_sft, release_repair
from experiments.post_training.capabilities172 import preference_pairs as pairs

SEQUENCE_LENGTH = 1024
DATA_SHA = "100b3beff939d2c77b2d9adef22b658492447082fdcc5acb35748b1ee4895c1f"


class Group(StrEnum):
    LONG_ERROR = "long_error"
    ALGEBRA = "algebra"
    GSM = "gsm"
    LONG_CORRECT = "long_correct"


COUNTS = {Group.LONG_ERROR: 16, Group.ALGEBRA: 20, Group.GSM: 12, Group.LONG_CORRECT: 16}
PAIR_COUNT = sum(COUNTS.values())


def contrast(task, prefix, positive, negative, group: Group, preprocess) -> pairs.Pair | None:
    """Require an identical final answer for brevity pairs and an incorrect loser otherwise."""
    brevity = group == Group.LONG_CORRECT
    mode = task.labels["ih172_mode"]
    for left in positive:
        size = len(left.ids)
        if size > (128 if mode == "gsm" else 320):
            break
        if group in (Group.ALGEBRA, Group.GSM):
            candidates = sorted(
                (r for r in negative if 0.8 <= len(r.ids) / size <= 1.25), key=lambda r: abs(len(r.ids) - size)
            )
        else:
            candidates = [
                r
                for r in (positive if brevity else negative)
                if len(r.ids) > 512 and (not brevity or left.message["content"] == r.message["content"])
            ]
        for right in candidates:
            kind = pairs.Kind.SHORTER if brevity else pairs.Kind(mode)
            match = pairs.checked_pair(task, prefix, kind, left, right, preprocess, sequence_length=SEQUENCE_LENGTH)
            if match:
                return match
    return None


def select(pool: dict[Group, dict[str, pairs.Pair]], counts: dict[Group, int]) -> list[dict]:
    """Reserve scarce long errors first and favor close lengths on correctness contrasts."""
    used = set()
    rows = []
    for group in Group:
        count = counts[group]

        def rank(key, group=group):
            pair = pool[group][key]
            gap = abs(pair.chosen - pair.rejected) / (pair.chosen + pair.rejected)
            return (
                gap if group in (Group.ALGEBRA, Group.GSM) else 0,
                hashlib.sha256(("long172:" + key).encode()).digest(),
            )

        keys = sorted(pool[group].keys() - used, key=rank)[:count]
        if len(keys) != count:
            raise ValueError(f"Found only {len(keys)} distinct questions for {group}")
        used.update(keys)
        rows.extend(pool[group][k].row for k in keys)
    random.Random(172).shuffle(rows)
    return rows


def prepare_rows(root: Path) -> list[dict]:
    """Exclude every prompt from the preceding DPO pass before choosing new pairs."""
    raw = (root / "preference" / compact_sft.TRAIN_FILE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pairs.DATA_SHA:
        raise ValueError("Expected the pinned first preference pass")
    used = {release_repair.question(json.loads(line)["chosen"][0]["content"]) for line in raw.splitlines()}
    if len(used) != len(pairs.Kind) * pairs.PER_KIND:
        raise ValueError("Repeated question in prior preference pass")
    tokenizer, preprocess, tasks, prompts, good, bad = pairs.training_pool(root)
    pool = defaultdict(dict)
    for key, task in tasks.items():
        if release_repair.question(task.context.events[0].content) in used:
            continue
        mode = task.labels["ih172_mode"]
        prefix = prompts[key]

        def clean(draws, mode=mode, prefix=prefix):
            return [
                reply
                for ids in sorted(draws, key=lambda x: (len(x), x))
                if len(prefix) + len(ids) <= SEQUENCE_LENGTH and (reply := pairs.clean_reply(list(ids), mode, tokenizer))
            ]

        positive = clean(good.get(key, ()))
        negative = clean(bad.get(key, ()))
        groups = (Group.GSM,) if mode == "gsm" else (Group.ALGEBRA, Group.LONG_ERROR, Group.LONG_CORRECT)
        for group in groups:
            if pair := contrast(task, prefix, positive, negative, group, preprocess):
                pool[group][key] = pair
    click.echo({g.value: len(pool[g]) for g in Group})
    return select(pool, COUNTS)


@click.command()
@click.argument("root", type=click.Path(path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
def prepare(root: Path, output: Path):
    rows = prepare_rows(root)
    raw = b"".join((json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode() for row in rows)
    digest = hashlib.sha256(raw).hexdigest()
    click.echo({"rows": len(rows), "sha256": digest})
    if digest != DATA_SHA:
        raise ValueError("Long preference data changed")
    with (output / compact_sft.TRAIN_FILE).open("xb") as stream:
        stream.write(raw)


if __name__ == "__main__":
    prepare()
