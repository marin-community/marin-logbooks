# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections import defaultdict, deque

import pytest
from p1_ifbench_direct import native_reply, verified_instruction_task
from p1_refill_ifbench_archive import select_inputs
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


def test_archive_refill_uses_new_sources_in_the_slots_assigned_namespace(tmp_path):
    qualification = {"manifest": "screened-reserve.json", "sha256": "pinned"}
    proposals = []
    for name, namespace, checker in (
        ("attempted", "count", "count:count_increment_word"),
        ("fresh", "count", "count:count_increment_word"),
        ("other", "copy", "copy:copying_multiple"),
    ):
        evidence = tmp_path / f"{name}.resources" / "seed" / "evidence.json"
        evidence.parent.mkdir(parents=True)
        evidence.write_text(json.dumps({
            **SEED,
            "seed_id": name,
            "seed_qualification": qualification,
            "capability_category": namespace,
            "registered_constraints": [checker],
        }))
        proposals.append({
            "proposal": str(tmp_path / f"{name}.proposal.json"),
            "seed_qualification": qualification,
            "capability_category": namespace,
        })
    count_slot = {"key": "count/new", "original_status": "count/original", "replacement_status": "count/screened"}
    slots = defaultdict(deque, {"count": deque([count_slot])})
    prior = {"items": [{"proposal": proposals[0]["proposal"]}]}

    [refill] = select_inputs(proposals, slots, prior, scale=True)

    assert refill.proposal == proposals[1]["proposal"]
    assert refill.original_status == count_slot["original_status"]
    assert refill.stratum == "count"
    assert refill.task.labels["capability_category"] == "count"
