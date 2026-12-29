# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit one pass on screened native replies from either verified collection."""

import hashlib
import json
import random
import re
from dataclasses import replace
from pathlib import Path

import click
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.execution.step_runner import StepRunner

from experiments.post_training.capabilities172 import (
    compact_sft,
    practice_report,
    release_direct,
    release_native,
    release_practice,
    release_worked,
)
from experiments.sft.launcher import HFModel, SFTPreset, SFTSpec

ARM = "selftrain"
EXAMPLE_ARM = "examplefit"
VERSION = "2026.12.29.1"
INITIALIZER_SHA = "f2f63d2c240cf84693de015165990d9b05d244cf6980933f36b71ff2ff071ddc"
SIZE = sum(release_native.PER_QUARTILE.values()) * release_direct.GROUPS


def release_preset(digest: str, arm: str, learning_rate: float) -> SFTPreset[SFTSpec]:
    """Initialize a single pass over the screened rows from the pinned release."""
    if not re.fullmatch("[a-f0-9]{64}", digest) or SIZE % compact_sft.BATCH:
        raise ValueError("Expected a training digest and complete batches")
    name = f"ih172/release28-{arm}/{digest}"
    source = ArtifactStep.adopt(f"inputs/{name}", VERSION, source=f"{arm}/{digest}", read_only=True)
    data = apply(f"documents/{name}", release_worked.stage, version=VERSION, source=source, digest=digest, output=OUT)
    return compact_sft.training_preset(
        arm,
        name,
        data,
        version=VERSION,
        seq_len=release_worked.SEQUENCE_LENGTH,
        updates=SIZE // compact_sft.BATCH,
        learning_rate=learning_rate,
    )


def examples_preset(digest: str) -> SFTPreset[SFTSpec]:
    return release_preset(digest, EXAMPLE_ARM, 2e-6)


def preset(digest: str, initializer: str) -> SFTPreset[SFTSpec]:
    """Use the previously verified weights with a fresh optimizer."""
    if hashlib.sha256(initializer.encode()).hexdigest() != INITIALIZER_SHA:
        raise ValueError("Expected the verified math-only step-23 export")
    base = release_preset(digest, ARM, 1e-6)
    model = base.recipe.model
    if not isinstance(model, HFModel):
        raise TypeError("Expected an HF initializer")
    return replace(base, recipe=replace(base.recipe, model=replace(model, model_ref=initializer)))


@click.group()
def cli():
    """Prepare or launch the single-pass fit."""


@cli.command()
@click.argument("directory", type=click.Path(path_type=Path, exists=True))
@click.argument("math_only", type=click.Path(path_type=Path, exists=True))
@click.argument("output", type=click.Path(path_type=Path, exists=True))
@click.option("--tokenizer", default="scratch/tokenizer")
@click.option("--collection", type=click.Choice([c.value for c in release_native.Collection]), default="native")
def prepare(directory: Path, math_only: Path, output: Path, tokenizer: str, collection: str):
    source = release_native.Collection(collection)
    arm = ARM if source == release_native.Collection.NATIVE else EXAMPLE_ARM
    if hashlib.sha256((Path(tokenizer) / "tokenizer.json").read_bytes()).hexdigest() != practice_report.TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer")
    tok = load_tokenizer(tokenizer)
    rows, stats = release_native.selection(release_native.audit(directory, math_only, tok, source))
    if len(rows) != SIZE:
        raise ValueError("Native collection missed a quota or length threshold")
    held = release_practice.prompts((directory / "practice.jsonl").read_bytes())
    patterns = {release_worked.pattern(row["question"]) for row in held}
    items = release_practice.training_questions((directory / compact_sft.TRAIN_FILE).read_bytes())
    if any(release_worked.pattern(item["question"]) in patterns for item in items):
        raise ValueError("Practice template in training")
    random.Random(f"{VERSION}/{arm}").shuffle(rows)
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    digest = hashlib.sha256(raw).hexdigest()
    if source == release_native.Collection.NATIVE:
        exported = output / "tokenizer"
        if hashlib.sha256((exported / "tokenizer.json").read_bytes()).hexdigest() != practice_report.TOKENIZER_SHA:
            raise ValueError("Unexpected exported tokenizer")
        initializer = json.loads((math_only / "mathonly.manifest").read_bytes())["uri"]
        recipe = preset(digest, initializer).recipe
        teacher = load_tokenizer(str(exported))
        for i, row in enumerate(rows):
            modes = row["chat_template_kwargs"]
            for messages in (row["messages"][:1], row["messages"]):
                kwargs = dict(tokenize=True, return_dict=False, add_generation_prompt=len(messages) == 1, **modes)
                if tok.apply_chat_template(messages, **kwargs) != teacher.apply_chat_template(messages, **kwargs):
                    raise ValueError(f"Export tokenizer differs at row {i}")
        render = compact_sft.render_stats(recipe, rows, ".", str(exported), teacher, digest, arm)
    else:
        render = compact_sft.render_stats(examples_preset(digest).recipe, rows, ".", tokenizer, tok, digest, arm)
    path = output / compact_sft.TRAIN_FILE
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Existing training file differs")
    else:
        with path.open("xb") as stream:
            stream.write(raw)
    click.echo(json.dumps(dict(render, audit=stats)))


@cli.command()
@click.argument("digest")
@click.option("--initializer", required=True)
@click.option("--run", is_flag=True)
def train(digest: str, initializer: str, run: bool):
    StepRunner().run([preset(digest, initializer).model().step.lower()], dry_run=not run)


@cli.command()
@click.argument("digest")
@click.option("--run", is_flag=True)
def train_examples(digest: str, run: bool):
    StepRunner().run([examples_preset(digest).model().step.lower()], dry_run=not run)


if __name__ == "__main__":
    cli()
