# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train one Snowball policy on thinking and direct stopping boundaries."""

import json
import random

import click
from marin.execution.build_context import resolve_version
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.rl.cli import rl_build_options
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import ConversationInput, TaskSpec, TextMessage

from experiments.post_training.capabilities172 import (
    compact_sft,
    materialize,
    release_direct,
    release_practice,
    release_rl,
)

ARM = "ih172-release28-dualstop"
MODE = "ih172_mode"
GSM_MONITOR = 64


def gsm_task(index: int, question: str, target: str) -> TaskSpec:
    """Use the direct practice prompt with the same anchored training verifier as algebra."""
    base = release_rl.algebra_task(index, question, target)
    options = release_practice.request_options({"family": "gsm", "question": question}, index)
    return base.model_copy(
        update={
            "id": f"{ARM}-{index}-gsm",
            "source": base.source.model_copy(update={"dataset": "ih172-worked/gsm"}),
            "context": ConversationInput(events=tuple(TextMessage(**message) for message in options["messages"])),
            "labels": {MODE: "gsm"},
        }
    )


def panels(raw: bytes) -> tuple[list[TaskSpec], list[TaskSpec]]:
    """Preserve the existing algebra split and mix direct items before synchronous sampling."""
    train, monitor = release_rl.panels(raw)
    references = {
        row["messages"][0]["content"]: row["messages"][-1]["content"] for row in map(json.loads, raw.splitlines())
    }
    questions = release_practice.training_questions(raw)
    if len({item["question"] for item in questions}) != len(questions):
        raise ValueError("Duplicate training question across modes")
    direct = [
        gsm_task(i, item["question"], release_direct.target_for("gsm", references[item["question"]]))
        for i, item in enumerate(questions)
        if item["family"] == "gsm"
    ]
    random.Random(release_rl.SEED).shuffle(direct)
    mixed = [task.model_copy(update={"labels": {MODE: "algebra"}}) for task in train] + direct[GSM_MONITOR:]
    random.Random(release_rl.SEED).shuffle(mixed)
    validation = [task.model_copy(update={"labels": {MODE: "algebra"}}) for task in monitor] + direct[:GSM_MONITOR]
    return mixed, validation


def stage(*, source: str, output: str) -> None:
    train, monitor = panels((StoragePath(source) / compact_sft.TRAIN_FILE).read_bytes())
    materialize.write_panel(output, "train.parquet", train)
    materialize.write_panel(output, "validation.parquet", monitor)


def experiment(version: str) -> ArtifactStep:
    data = apply(f"datasets/{ARM}", stage, version=version, source=release_rl.worked_source(), output=OUT)
    return release_rl.training_step(ARM, version, release_rl.stopping_preset(), data)


@click.command()
@rl_build_options
def main() -> ArtifactStep:
    return experiment(resolve_version(ARM, None))


if __name__ == "__main__":
    main()
