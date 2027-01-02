# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build disjoint preference pairs from the six verified mixed-mode training archives."""

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import click
from levanter.data.text.preference import PreferenceChatLmDatasetFormat
from levanter.tokenizers import load_tokenizer
from taskcompendium.grading import grade_answer
from taskcompendium.models import ConversationTrace, GradingAttempt, TaskSpec, TextMessage

from experiments.post_training.capabilities172 import (
    compact_sft,
    practice_report,
    release_distill,
    release_dual,
    release_native,
    release_practice,
    release_repair,
)
from experiments.post_training.capabilities172.release_meter import END_THINK, START_THINK

DATA_SHA = "5752727fa9df2d44864faa93745087d2b4897ef3d673d8adc1e086dd689ae1b2"
PER_KIND = 48
SEQUENCE_LENGTH = 512
MAX_ALTERNATIVE = 384


class Kind(StrEnum):
    GSM = "gsm"
    BOUNDARY = "boundary"
    ALGEBRA = "algebra"
    SHORTER = "shorter"


@dataclass(frozen=True)
class Reply:
    ids: list[int]
    message: dict[str, str]


@dataclass(frozen=True)
class Pair:
    row: dict
    chosen: int
    rejected: int


def incorrect_draws(root: Path) -> dict[str, set[tuple[int, ...]]]:
    """Use completed incorrect draws from the same archives checked by training_draws."""
    result = defaultdict(set)
    for arm in release_repair.SOURCE_ARMS:
        with (root / arm / "archived-rollouts.jsonl").open() as stream:
            for line in stream:
                record = json.loads(line)
                attempt = record["attempt"]
                if attempt["phase"] != "train" or attempt["stop_reason"] != "stop":
                    continue
                (grade,) = attempt["grades"]
                if grade["source"] != "task_grading" or grade["status"] != "graded" or grade["score"] != 0:
                    continue
                (conversation,) = record["conversations"]
                _, response = conversation["messages"]
                result[attempt["task_id"]].add(tuple(response["generation"]["response_token_ids"]))
    return result


def clean_reply(ids: list[int], mode: str, tokenizer) -> Reply | None:
    """Preserve the original reasoning and final answer tokens on both sides."""
    spans = release_native.spans(ids, mode)
    if not spans or release_distill.repeated_span(ids):
        return None
    if any(i >= 128000 and i not in (START_THINK, END_THINK) for i in ids[:-1]):
        return None
    work, answer = (tokenizer.decode(span, skip_special_tokens=False) for span in spans)
    before, marker, box = answer.partition(r"\boxed{")
    if not marker or not box.endswith("}") or marker in box:
        return None
    message = {"role": "assistant", "content": answer}
    if mode == "algebra":
        if not work.strip() or before:
            return None
        message["reasoning_content"] = work
    elif not before.strip():
        return None
    return Reply(ids, message)


def grade(task: TaskSpec, reply: Reply) -> float:
    final = TextMessage(role="assistant", content=reply.message["content"])
    trace = ConversationTrace(events=(*task.context.events, final))
    return grade_answer(task, GradingAttempt(conversation=trace, stop_reason="stop")).reward


def checked_pair(
    task: TaskSpec,
    prefix: list[int],
    kind: Kind,
    left: Reply,
    right: Reply,
    preprocess,
    *,
    sequence_length: int = SEQUENCE_LENGTH,
) -> Pair | None:
    """Regrade both alternatives and verify exact tokenization and assistant loss masks."""
    if len(prefix) + max(len(left.ids), len(right.ids)) > sequence_length:
        return None
    if grade(task, left) != 1 or grade(task, right) != int(kind in (Kind.BOUNDARY, Kind.SHORTER)):
        return None
    user = {"role": "user", "content": task.context.events[0].content}
    row = {
        "chosen": [user, left.message],
        "rejected": [user, right.message],
        "chat_template_kwargs": {"enable_thinking": task.labels["ih172_mode"] == "algebra"},
    }
    (sample,) = preprocess([row])
    for side, reply in (("chosen", left), ("rejected", right)):
        if sample[f"{side}_input_ids"].tolist() != prefix + reply.ids:
            return None
        if sample[f"{side}_assistant_masks"].tolist() != [0] * len(prefix) + [1] * len(reply.ids):
            return None
    return Pair(row, len(left.ids), len(right.ids))


def question_pairs(task: TaskSpec, prefix, correct, incorrect, tokenizer, preprocess) -> dict[Kind, Pair]:
    """Take the shortest viable winner and closest eligible alternative for each comparison."""
    mode = task.labels["ih172_mode"]
    limit = release_repair.DIRECT_LIMIT if mode == "gsm" else release_repair.ALGEBRA_LIMIT
    result = {}
    ordered = sorted(correct, key=lambda t: (len(t), t))
    if mode == "gsm":
        for ids in ordered:
            if END_THINK not in ids:
                continue
            fixed = release_repair.candidate(list(ids), mode, tokenizer)
            if fixed is None:
                continue
            original = tokenizer.decode(ids[:-1], skip_special_tokens=False)
            left = Reply(fixed.tokens, fixed.row["messages"][0])
            right = Reply(list(ids), {"role": "assistant", "content": original})
            if pair := checked_pair(task, prefix, Kind.BOUNDARY, left, right, preprocess):
                if left.message["content"] != original.replace("<|end_think|>", " "):
                    raise ValueError("Boundary change affected other text")
                result[Kind.BOUNDARY] = pair
                break

    def clean(choices):
        for tokens in choices:
            if len(tokens) <= MAX_ALTERNATIVE and (reply := clean_reply(list(tokens), mode, tokenizer)):
                yield reply

    positive = list(clean(ordered))
    negative = list(clean(sorted(incorrect, key=lambda t: (len(t), t))))
    groups = [(Kind(mode), negative, 0.8, 1.25)]
    if mode == "algebra":
        groups.append((Kind.SHORTER, positive, 1.5, 2.5))
    for kind, alternatives, lower, upper in groups:
        for left in positive:
            length = len(left.ids)
            if length > limit:
                break
            eligible = [r for r in alternatives if lower <= len(r.ids) / length <= upper]
            for right in sorted(eligible, key=lambda r: abs(len(r.ids) - length)):
                if pair := checked_pair(task, prefix, kind, left, right, preprocess):
                    # Freeze the first match before checking whether the final box stayed fixed.
                    if kind != Kind.SHORTER or left.message["content"] == right.message["content"]:
                        result[kind] = pair
                    break
            else:
                continue
            break
    return result


def select(pool: dict[Kind, dict[str, Pair]], count: int) -> list[dict]:
    """Prefer prompts unique to a comparison and avoid reusing any prompt."""
    used = set()
    rows = []
    for mode, control in ((Kind.GSM, Kind.BOUNDARY), (Kind.ALGEBRA, Kind.SHORTER)):
        for kind, other in ((mode, control), (control, mode)):

            def order(key, kind=kind, other=other, mode=mode):
                pair = pool[kind][key]
                gap = abs(pair.chosen - pair.rejected) / (pair.chosen + pair.rejected) if kind == mode else 0
                return key in pool[other], gap, hashlib.sha256(("pref172:" + key).encode()).digest()

            keys = sorted(pool[kind].keys() - used, key=order)[:count]
            if len(keys) != count:
                raise ValueError(f"Insufficient distinct pairs for {kind}")
            used.update(keys)
            rows.extend(pool[kind][key].row for key in keys)
    random.Random(172).shuffle(rows)
    return rows


def training_pool(root: Path):
    """Load the six mixed training archives and check held-out separation."""
    path = root / "risk/tokenizer"
    if hashlib.sha256((path / "tokenizer.json").read_bytes()).hexdigest() != practice_report.TOKENIZER_SHA:
        raise ValueError("Changed tokenizer")
    tokenizer = load_tokenizer(str(path))
    preprocess = PreferenceChatLmDatasetFormat().build_preprocessor(tokenizer)
    train, monitor = release_dual.panels((root / "practice/verified.jsonl").read_bytes())
    panel = release_practice.prompts((root / "practice/practice.jsonl").read_bytes())
    held = {release_repair.question(t.context.events[0].content) for t in monitor}
    held.update(release_repair.question(row["question"]) for row in panel)
    questions = {release_repair.question(t.context.events[0].content) for t in train}
    if len(questions) != 560 or questions & held:
        raise ValueError("Unexpected training population or held-out overlap")
    tasks = {t.id: t for t in train}
    prompts = {
        r["task"]["id"]: r["tokens"] for r in json.loads((root / "dualstop/preflight.json").read_bytes())["examples"]
    }
    good = release_repair.training_draws(root, tasks, prompts)
    bad = incorrect_draws(root)
    return tokenizer, preprocess, tasks, prompts, good, bad


@click.command()
@click.argument("root", type=click.Path(path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
def prepare(root: Path, output: Path):
    """Rebuild the frozen pairs using the exported Repair tokenizer."""
    tokenizer, preprocess, tasks, prompts, good, bad = training_pool(root)
    pool = defaultdict(dict)
    for key, draws in good.items():
        pairs = question_pairs(tasks[key], prompts[key], draws, bad[key], tokenizer, preprocess)
        for kind, pair in pairs.items():
            pool[kind][key] = pair
    rows = select(pool, PER_KIND)
    raw = b"".join((json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode() for row in rows)
    if hashlib.sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError("Preference data changed")
    with (output / compact_sft.TRAIN_FILE).open("xb") as out:
        out.write(raw)
    click.echo(json.dumps({"rows": len(rows), "sha256": DATA_SHA}))


if __name__ == "__main__":
    prepare()
