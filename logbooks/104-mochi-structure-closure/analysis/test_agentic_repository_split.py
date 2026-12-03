# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import json

from agentic_repository_split import partition, repository_evidence
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource


def _task(identity, instruction, resources=ResourceGroups()):
    return TaskSpec(
        id=identity,
        context=ConversationInput(events=(TextMessage(role="user", content=instruction),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=NoGrader(reason="Repository provenance fixture"),
        source=Source(dataset="fixture", revision="1", row=identity, importer_revision="1"),
        resources=resources,
    )


def test_repository_snapshots_and_task_variants_cannot_cross_the_split():
    tasks = [
        _task("case-a", "git clone https://github.com/swesmith/team__project.abcdef12 ."),
        _task("case-b", "git clone https://github.com/swesmith/team__project.12345678.git ."),
    ]
    evidence = [repository_evidence(task) for task in tasks]
    assert evidence[0]["mirrors"] != evidence[1]["mirrors"]
    assert [item["repository_group"] for item in evidence] == ["team__project", "team__project"]
    assert len({partition(item["repository_group"]) for item in evidence}) == 1


def test_inline_bootstrap_is_evidence_but_missing_or_ambiguous_origins_are_not_guessed():
    resources = ResourceGroups(
        worker=(
            inline_resource(
                "taskcompendium-repository-setup.sh", b"git clone https://github.com/swesmith/org__repo.abcdef12 ."
            ),
        )
    )
    assert repository_evidence(_task("resource-only", "Fix the bug", resources))["repository_group"] == "org__repo"
    archive = ResourceGroups(
        verifier=(inline_resource("instruction.md", b"git clone https://github.com/swesmith/org__repo.abcdef12 ."),)
    )
    assert repository_evidence(_task("archived-instruction", "Fix the bug", archive))["repository_group"] == "org__repo"
    assert repository_evidence(_task("no-origin", "Fix the bug"))["repository_group"] is None
    ambiguous = _task(
        "ambiguous",
        "git clone https://github.com/swesmith/org__one.abcdef12 .\n"
        "git clone https://github.com/swesmith/org__two.abcdef12 .",
    )
    assert repository_evidence(ambiguous)["repository_group"] is None


def test_encoded_bootstrap_repository_groups_snapshots_without_executing_setup():
    tasks = []
    for snapshot in ("abcdef12", "12345678"):
        payload = {
            "repository": f"https://github.com/swesmith/org__repo.{snapshot}",
            "reference": "unused-private-label",
        }
        encoded = base64.b64encode(json.dumps(payload).encode()).decode()
        task = _task(snapshot, "Fix the bug")
        tasks.append(
            task.model_copy(
                update={
                    "environment_requirements": EnvironmentRequirements(
                        setup_commands=(f"python3 -I -S /opt/long-loop-swe/grading.py bootstrap {encoded}",)
                    )
                }
            )
        )
    evidence = [repository_evidence(task) for task in tasks]
    assert [row["repository_group"] for row in evidence] == ["org__repo", "org__repo"]
    assert evidence[0]["bootstrap_command_sha256"] != evidence[1]["bootstrap_command_sha256"]
    assert len({partition(row["repository_group"]) for row in evidence}) == 1
