# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Continue Dualshort on corrected direct endings and short, intact algebra responses."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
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
from experiments.post_training.capabilities172.release_meter import END_THINK, START_THINK
from experiments.sft.launcher import HFModel, SFTPreset, SFTSpec

ARM = "repair"
VERSION = "2027.01.01.15"
SOURCE_ARMS = ("dualshort", "dualmore", "dualmedian", "dualtail", "dualboth", "both13")
PER_MODE = 64
DIRECT_LIMIT = 128
ALGEBRA_LIMIT = 192
INITIALIZER_SHA = "1514375193c245ea79306b49fc220a08e457fa6fe7b060b3a7bf1d5170682fe4"
DATA_SHA = "f2b2078084aa7ae4f3b0f604fea6e369876e891edbf34fc7e730d638e1a03660"


@dataclass(frozen=True)
class Example:
    row: dict
    tokens: list[int]
    loss_start: int


def direct_template() -> str:
    """Keep the model's work in context and start supervision at the space before the box."""
    prefix, _, suffix = release_distill.assistant_template_parts()
    return (
        prefix
        + r"""{%- set work,box = (text(content)|trim).rsplit(' \\boxed{', 1) -%}
    {{- work -}}
    {% generation %}{{- ' \\boxed{' ~ box -}}"""
        + suffix
    )


def candidate(ids: list[int], mode: str, tokenizer) -> Example | None:
    """Require a terminal box and preserve all tokens before a direct mode violation."""
    options = {"enable_thinking": mode == "algebra"}
    reply = {"role": "assistant"}
    loss_start = 0
    if mode == "gsm":
        if ids.count(END_THINK) != 1 or START_THINK in ids:
            return None
        loss_start = ids.index(END_THINK)
        work = tokenizer.decode(ids[:loss_start], skip_special_tokens=False)
        if not work.endswith((".", "!", "?")):
            return None
        box = tokenizer.decode(ids[loss_start + 1 : -1], skip_special_tokens=False)
        content = work + " " + box
        encoded = tokenizer.encode(content, add_special_tokens=False)
        if encoded[:loss_start] != ids[:loss_start] or len(encoded) + 1 > DIRECT_LIMIT:
            return None
        if release_distill.repeated_span(ids[:loss_start] + ids[loss_start + 1 :]):
            return None
        options["chat_template"] = direct_template()
        reply["content"] = content
        ids = [*encoded, release_native.TURN_END]
    elif mode == "algebra":
        if len(ids) > ALGEBRA_LIMIT or release_distill.repeated_span(ids):
            return None
        parts = release_native.spans(ids, mode)
        if parts is None:
            return None
        reasoning, final = parts
        work = tokenizer.decode(reasoning, skip_special_tokens=False)
        if not work.strip():
            return None
        box = tokenizer.decode(final, skip_special_tokens=False)
        reply.update(reasoning_content=work, content=box)
    else:
        raise ValueError("Unknown training mode")
    if not box.startswith(r"\boxed{") or not box.endswith("}") or box.count(r"\boxed{") != 1:
        return None
    if any(t >= 128000 and t not in (START_THINK, END_THINK) for t in ids[:-1]):
        return None
    return Example({"messages": [reply], "chat_template_kwargs": options}, ids, loss_start)


def training_draws(
    root: Path, tasks: dict[str, TaskSpec], prompts: dict[str, list[int]]
) -> dict[str, set[tuple[int, ...]]]:
    """Read only first-attempt, verified training completions from the mixed trials."""
    draws = defaultdict(set)
    for arm in SOURCE_ARMS:
        directory = root / arm
        attempt = (directory / "trainer.name").read_text().strip().split("-")[-1]
        replay = json.loads((directory / "verified-replay").read_bytes())
        seen = set()
        with (directory / "archived-rollouts.jsonl").open() as stream:
            for line in stream:
                record = json.loads(line)
                a = record["attempt"]
                if a["phase"] != "train":
                    continue
                if a["attempt_id"] != attempt or a["retry_index"] or a["rollout_id"] in seen:
                    raise ValueError("Unexpected or repeated training draw")
                seen.add(a["rollout_id"])
                task = tasks[a["task_id"]]
                (conversation,) = record["conversations"]
                _, response = conversation["messages"]
                g = response["generation"]
                if g["prompt_token_ids"] != prompts[task.id] or g["stop_reason"] != a["stop_reason"]:
                    raise ValueError("Archived prompt or stop reason mismatch")
                (grade,) = a["grades"]
                if grade["source"] != "task_grading" or grade["status"] != "graded" or grade["score"] != 1:
                    continue
                ids = g["response_token_ids"]
                if g["stop_reason"] == "stop" and ids[-1:] == [release_native.TURN_END]:
                    draws[task.id].add(tuple(ids))
        if len(seen) != 512 * len(replay["training"]):
            raise ValueError(f"Incomplete training archive for {arm}")
    return draws


def question(text: str) -> str:
    return " ".join(text.removesuffix(r" Give your final answer in \boxed{}.").casefold().split())


def preset(initializer: str) -> SFTPreset[SFTSpec]:
    """Take four updates from the verified Dualshort export with a fresh optimizer."""
    if hashlib.sha256(initializer.encode()).hexdigest() != INITIALIZER_SHA:
        raise ValueError("Expected Dualshort step 16")
    name = f"ih172/release28-{ARM}/{DATA_SHA}"
    source = ArtifactStep.adopt(f"inputs/{name}", VERSION, source=f"{ARM}/{DATA_SHA}", read_only=True)
    data = apply(f"documents/{name}", release_worked.stage, version=VERSION, source=source, digest=DATA_SHA, output=OUT)
    base = compact_sft.training_preset(
        ARM,
        name,
        data,
        version=VERSION,
        seq_len=release_worked.SEQUENCE_LENGTH,
        updates=2 * PER_MODE // compact_sft.BATCH,
        learning_rate=1e-6,
    )
    model = base.recipe.model
    if not isinstance(model, HFModel):
        raise TypeError("Expected an HF initializer")
    return replace(base, recipe=replace(base.recipe, model=replace(model, model_ref=initializer)))


@click.group()
def cli():
    """Prepare and train the direct ending experiment."""


@cli.command()
@click.argument("root", type=click.Path(path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
def prepare(root: Path, output: Path):
    """Regrade, render and verify the frozen selection against the exported tokenizer."""
    manifest = json.loads((root / "dualshort/dualshort.manifest").read_bytes())
    recipe = preset(manifest["uri"]).recipe
    path = output / "tokenizer"
    if hashlib.sha256((path / "tokenizer.json").read_bytes()).hexdigest() != practice_report.TOKENIZER_SHA:
        raise ValueError("Changed tokenizer")
    tokenizer = load_tokenizer(str(path))
    fmt = compact_sft.build_chat_data_config(recipe, ["."], str(path)).components["compact"].format
    preprocess = fmt.build_preprocessor(tokenizer)
    train, monitor = release_dual.panels((root / "practice/verified.jsonl").read_bytes())
    panel = release_practice.prompts((root / "practice/practice.jsonl").read_bytes())
    held = {question(t.context.events[0].content) for t in monitor} | {question(r["question"]) for r in panel}
    questions = {question(t.context.events[0].content) for t in train}
    if len(questions) != 560 or questions & held:
        raise ValueError("Unexpected training population or held-out overlap")
    tasks = {t.id: t for t in train}
    prompts = {
        r["task"]["id"]: r["tokens"] for r in json.loads((root / "dualstop/preflight.json").read_bytes())["examples"]
    }
    draws = training_draws(root, tasks, prompts)
    selected = defaultdict(dict)
    for key, choices in sorted(draws.items()):
        task = tasks[key]
        mode = task.labels["ih172_mode"]
        for tokens in sorted(choices, key=lambda ids: (len(ids), ids)):
            example = candidate(list(tokens), mode, tokenizer)
            if example is None:
                continue
            row = example.row
            answer = row["messages"][-1]["content"]
            trace = ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=answer)))
            if grade_answer(task, GradingAttempt(conversation=trace, stop_reason="stop")).reward != 1:
                continue
            row["messages"].insert(0, {"role": "user", "content": task.context.events[0].content})
            selected[mode][key] = example
            break
    rows = []
    supervised = Counter()
    for mode in ("gsm", "algebra"):
        keys = sorted(selected[mode], key=lambda k: hashlib.sha256(("repair172:" + k).encode()).digest())[:PER_MODE]
        if len(keys) != PER_MODE:
            raise ValueError(f"Insufficient verified {mode} questions")
        samples = preprocess([selected[mode][k].row for k in keys])
        for key, sample in zip(keys, samples, strict=True):
            ex = selected[mode][key]
            ids = prompts[key] + ex.tokens
            first = len(prompts[key]) + ex.loss_start
            if sample["input_ids"].tolist() != ids or len(ids) > recipe.seq_len:
                raise ValueError("Token mismatch or truncation")
            if sample["assistant_masks"].tolist() != [0] * first + [1] * (len(ids) - first):
                raise ValueError("Unexpected supervised positions")
            supervised[mode] += len(ids) - first
            rows.append(ex.row)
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
