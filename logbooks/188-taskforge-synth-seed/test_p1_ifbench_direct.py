# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from p1_ifbench_direct import native_reply, verified_instruction_task
from taskcompendium.models import verifyit_spec
from taskforge.model.quality import QualityProfile
from taskforge.stages.quality import visible_checks, visible_text
from taskforge.stages.quality_contract import IFBENCH_NAMESPACES
from verifyit.candidate import grade_candidate

SEED = {
    "seed_id": "independent-instructions",
    "source_revision": "pinned-source",
    "screen": "Atlas Brook Cloud Drift Elms Flint Grove Heath Iris Juniper Knoll Lake Meadow Night",
}


@pytest.mark.parametrize("namespace", IFBENCH_NAMESPACES)
def test_materialized_instruction_checks_reference_and_independent_negative(namespace):
    words = ("atlas", "brook", "cloud", "drift", "elms", "flint", "grove", "heath")
    assigned = native_reply(namespace, words)[3].name
    source = {**SEED, "capability_category": namespace, "registered_constraints": [assigned]}
    task, controls = verified_instruction_task("example", source)
    spec = verifyit_spec(task.grader)
    assert [grade_candidate(spec, control.candidate.reply, {}).reward for control in controls] == [1.0, 0.0]
    assert not any(
        result.findings
        for result in visible_checks(task, visible_text(task), document_only=False, profile=QualityProfile.IFBENCH)
    )


def test_materialization_rejects_a_seed_without_the_checker_it_needs():
    source = {**SEED, "capability_category": "count", "registered_constraints": ["count:count_unique"]}
    with pytest.raises(ValueError, match="does not permit"):
        verified_instruction_task("example", source)
