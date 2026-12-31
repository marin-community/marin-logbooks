# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from p1_closed_form import states_closed_form
from p1_round_four_formats import MissingStdioSampleError, repair_format
from rolloutengine.test_support import arithmetic_task
from taskcompendium.grader import verifyit_package
from taskcompendium.models import GraderMachine, ResourceGroups, TextMessage, verifyit_spec
from taskcompendium.runtime.resources import inline_resource
from taskforge.lowering import requirements
from taskforge.policy import GRADER_BASE_IMAGE
from taskforge.stages.stdio_samples import samples_in_prompt
from verifyit.spec import MathSpec, StdioSpec


def test_closed_form_repair_preserves_the_math_and_makes_the_format_explicit() -> None:
    spec = MathSpec("1.50", reject_conflicting_boxes=True)
    task = arithmetic_task(
        context={"events": (TextMessage(role="user", content="Find the ratio."),)},
        grader=verifyit_package(spec).grader,
    )
    repaired = repair_format(task, "imo-answerbench")
    assert states_closed_form(repaired, spec)
    assert repaired.context.events[-1].content.startswith("Find the ratio.\n")
    assert verifyit_spec(repaired.grader) == spec
    assert repair_format(repaired, "imo-answerbench") == repaired


def test_sample_repair_uses_an_existing_nonempty_case() -> None:
    spec = StdioSpec(command="python3 solution.py", submission_path="/app/solution.py")
    placement = GraderMachine(environment=requirements(image=GRADER_BASE_IMAGE))
    task = arithmetic_task(
        grader=verifyit_package(spec, placement=placement).grader,
        resources=ResourceGroups(
            verifier=(
                inline_resource("cases/input_1.txt", b"\n"),
                inline_resource("cases/output_1.txt", b"0\n"),
                inline_resource("cases/input_2.txt", b"2 3\n"),
                inline_resource("cases/output_2.txt", b"5\n"),
            )
        ),
    )
    repaired = repair_format(task, "livecodebench")
    assert samples_in_prompt(repaired) == ((b"2 3\n", b"5\n"),)
    assert repaired.grader == task.grader
    assert repaired.resources == task.resources
    assert repair_format(repaired, "livecodebench") == repaired


def test_sample_repair_refuses_unrepresentable_existing_output() -> None:
    spec = StdioSpec(command="python3 solution.py", submission_path="/app/solution.py")
    placement = GraderMachine(environment=requirements(image=GRADER_BASE_IMAGE))
    task = arithmetic_task(
        grader=verifyit_package(spec, placement=placement).grader,
        resources=ResourceGroups(
            verifier=(
                inline_resource("cases/input_1.txt", b"2 3\n"),
                inline_resource("cases/output_1.txt", b"5"),
            )
        ),
    )
    with pytest.raises(MissingStdioSampleError, match="no verbatim sample"):
        repair_format(task, "livecodebench")
