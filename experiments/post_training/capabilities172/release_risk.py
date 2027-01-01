# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train on compact correct responses to questions with observed training errors."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import click
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.execution.step_runner import StepRunner
from taskcompendium.grading import grade_answer
from taskcompendium.models import ConversationTrace, GradingAttempt, TaskSpec, TextMessage

from experiments.post_training.capabilities172 import (
    compact_sft,
    practice_report,
    release_distill,
    release_dual,
    release_native,
    release_practice,
    release_worked,
)
from experiments.post_training.capabilities172 import (
    release_repair as repair,
)
from experiments.sft.launcher import HFModel, SFTPreset, SFTSpec

ARM = "risk"
VERSION = "2027.01.01.16"
INITIALIZER_SHA = "ec12e1b53ecc3af617b7337b54273952e408f1432fc9fdc6e930811b165549ee"
DATA_SHA = "fac294fcca9011427cf0ef8a31526b599cf6a6fbb2ef273960dc3beff7f90bec"


@dataclass
class History:
    total: int = 0
    wrong: int = 0
    direct_faults: int = 0

    def priority(self) -> Fraction:
        return Fraction(self.wrong + self.direct_faults, self.total)


def histories(root: Path, tasks: dict[str, TaskSpec]) -> dict[str, History]:
    """Count each training draw once, including cutoffs in the denominator."""
    result = defaultdict(History)
    for arm in repair.SOURCE_ARMS:
        with (root / arm / "archived-rollouts.jsonl").open() as stream:
            for line in stream:
                record = json.loads(line)
                attempt = record["attempt"]
                if attempt["phase"] != "train":
                    continue
                key = attempt["task_id"]
                mode = tasks[key].labels["ih172_mode"]
                counts = result[key]
                counts.total += 1
                if attempt["stop_reason"] != "stop":
                    continue
                (conversation,) = record["conversations"]
                _, response = conversation["messages"]
                ids = response["generation"]["response_token_ids"]
                if release_native.spans(ids, mode) is None:
                    counts.direct_faults += int(mode == "gsm")
                    continue
                (grade,) = attempt["grades"]
                if grade["source"] != "task_grading" or grade["status"] != "graded":
                    raise ValueError("Missing grade on completed training draw")
                counts.wrong += int(grade["score"] != 1)
    if result.keys() != tasks.keys():
        raise ValueError("Incomplete training coverage")
    return result


def ranked_keys(keys: list[str], counts: dict[str, History]) -> list[str]:
    """Require an actual error and prioritize its frequency plus direct mode faults."""
    eligible = [k for k in keys if counts[k].wrong]
    return sorted(eligible, key=lambda k: (-counts[k].priority(), hashlib.sha256(("risk172:" + k).encode()).digest()))


def candidate(ids: list[int], mode: str, tokenizer) -> repair.Example | None:
    """Keep intact clean responses and supervise the entire assistant turn."""
    if mode != "gsm":
        return repair.candidate(ids, mode, tokenizer)
    if len(ids) > repair.DIRECT_LIMIT or release_native.spans(ids, mode) is None:
        return None
    if release_distill.repeated_span(ids) or any(token >= 128000 for token in ids[:-1]):
        return None
    content = tokenizer.decode(ids[:-1], skip_special_tokens=False)
    work, marker, box = content.partition(r"\boxed{")
    if not work.strip() or not marker or not box.endswith("}") or marker in box:
        return None
    row = {"messages": [{"role": "assistant", "content": content}], "chat_template_kwargs": {"enable_thinking": False}}
    return repair.Example(row, ids, 0)


def preset(initializer: str) -> SFTPreset[SFTSpec]:
    """Take four updates from the verified repair export with a fresh optimizer."""
    if hashlib.sha256(initializer.encode()).hexdigest() != INITIALIZER_SHA:
        raise ValueError("Expected repair step 3")
    name = f"ih172/release28-{ARM}/{DATA_SHA}"
    source = ArtifactStep.adopt(f"inputs/{name}", VERSION, source=f"{ARM}/{DATA_SHA}", read_only=True)
    data = apply(f"documents/{name}", release_worked.stage, version=VERSION, source=source, digest=DATA_SHA, output=OUT)
    base = compact_sft.training_preset(
        ARM,
        name,
        data,
        version=VERSION,
        seq_len=release_worked.SEQUENCE_LENGTH,
        updates=2 * repair.PER_MODE // compact_sft.BATCH,
        learning_rate=5e-7,
    )
    model = base.recipe.model
    if not isinstance(model, HFModel):
        raise TypeError("Expected an HF initializer")
    return replace(base, recipe=replace(base.recipe, model=replace(model, model_ref=initializer)))


@click.group()
def cli():
    """Prepare and train the training error experiment."""


@cli.command()
@click.argument("root", type=click.Path(path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
def prepare(root: Path, output: Path):
    """Regrade, render and verify the frozen selection against the exported tokenizer."""
    manifest = json.loads((root / "repair/repair.manifest").read_bytes())
    recipe = preset(manifest["uri"]).recipe
    path = output / "tokenizer"
    if hashlib.sha256((path / "tokenizer.json").read_bytes()).hexdigest() != practice_report.TOKENIZER_SHA:
        raise ValueError("Changed tokenizer")
    tokenizer = load_tokenizer(str(path))
    fmt = compact_sft.build_chat_data_config(recipe, ["."], str(path)).components["compact"].format
    preprocess = fmt.build_preprocessor(tokenizer)
    train, monitor = release_dual.panels((root / "practice/verified.jsonl").read_bytes())
    panel = release_practice.prompts((root / "practice/practice.jsonl").read_bytes())
    held = {repair.question(t.context.events[0].content) for t in monitor} | {
        repair.question(r["question"]) for r in panel
    }
    questions = {repair.question(t.context.events[0].content) for t in train}
    if len(questions) != 560 or questions & held:
        raise ValueError("Unexpected training population or held-out overlap")
    tasks = {t.id: t for t in train}
    prompts = {
        r["task"]["id"]: r["tokens"] for r in json.loads((root / "dualstop/preflight.json").read_bytes())["examples"]
    }
    draws = repair.training_draws(root, tasks, prompts)
    counts = histories(root, tasks)
    selected = defaultdict(list)
    for key in ranked_keys(list(draws), counts):
        task = tasks[key]
        mode = task.labels["ih172_mode"]
        if len(selected[mode]) == repair.PER_MODE:
            continue
        for tokens in sorted(draws[key], key=lambda ids: (len(ids), ids)):
            example = candidate(list(tokens), mode, tokenizer)
            if example is None:
                continue
            row = example.row
            answer = row["messages"][-1]["content"]
            trace = ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=answer)))
            if grade_answer(task, GradingAttempt(conversation=trace, stop_reason="stop")).reward != 1:
                continue
            row["messages"].insert(0, {"role": "user", "content": task.context.events[0].content})
            (sample,) = preprocess([row])
            if sample["input_ids"].tolist() != prompts[key] + example.tokens:
                continue
            if sample["assistant_masks"].tolist() != [0] * len(prompts[key]) + [1] * len(example.tokens):
                continue
            if len(prompts[key]) + len(example.tokens) > recipe.seq_len:
                raise ValueError("Training sample too long")
            selected[mode].append(example)
            break
    rows = []
    supervised = Counter()
    for mode in ("gsm", "algebra"):
        if len(selected[mode]) != repair.PER_MODE:
            raise ValueError(f"Insufficient verified {mode} questions")
        supervised[mode] = sum(len(ex.tokens) for ex in selected[mode])
        rows.extend(ex.row for ex in selected[mode])
    random.Random(172).shuffle(rows)
    raw = b"".join((json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode() for row in rows)
    if hashlib.sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError("Selection changed")
    with (output / compact_sft.TRAIN_FILE).open("xb") as out:
        out.write(raw)
    click.echo(json.dumps({"rows": len(rows), "supervised": supervised, "sha256": DATA_SHA}))


@cli.command()
@click.option("--initializer", required=True)
@click.option("--run", is_flag=True)
def train(initializer: str, run: bool):
    StepRunner().run([preset(initializer).model().step.lower()], dry_run=not run)


if __name__ == "__main__":
    cli()
