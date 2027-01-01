# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from p1_direct_materialization import stage_native_input
from p1_ifbench_direct import verified_instruction_task
from p1_screened_status import effective_slots, screened_slots, slot_status_paths
from p1_simpleqa_direct import question_and_aliases
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import source_controls


def test_direct_replacement_does_not_hide_other_cohort_status(tmp_path):
    pilot = StoragePath(str(tmp_path))
    runs = pilot / "chat"
    first = runs / "v11-fresh-ifbench-deepseek-01/ifbench/1/status.json"
    second = runs / "v11-fresh-ifbench-deepseek-01/ifbench/2/status.json"
    first.write_text(json.dumps({"terminal": "abandoned"}))
    second.write_text(json.dumps({"terminal": "accepted"}))
    checked = pilot / "direct-materialization/ifbench/checked/1/status.json"
    checked.write_text(json.dumps({"terminal": "accepted"}))
    manifest = pilot / "protocol/direct-materialization/accepted-chat-ifbench.json"
    row = {
        "original_status": str(first),
        "previous_effective_status": str(first),
        "replacement_status": str(checked),
        "final_digest": "checked",
    }
    manifest.write_text(json.dumps({"slots": [row]}))
    assert screened_slots(runs) == {}
    assert dict(slot_status_paths(runs, effective_slots(runs))) == {str(first): checked, str(second): second}
    manifest.write_text(json.dumps({"slots": [{**row, "previous_effective_status": str(second)}]}))
    with pytest.raises(ValueError, match="unaccepted pilot checkpoint"):
        effective_slots(runs)


@pytest.mark.parametrize(
    "value,question_wording,aliases",
    (
        ("1915", "In what year", ("1915",)),
        ("1915-03", "In what month and year", ("March 1915", "1915-03")),
        ("1915-03-04", "On what date", ("1915-03-04", "4 March 1915", "March 4, 1915")),
    ),
)
def test_simpleqa_question_matches_the_reference_precision(value, question_wording, aliases):
    seed = {
        "title": "816 Juliana",
        "property": "P575",
        "world_relation": "discovery date of a numbered minor planet",
        "reference_urls": ["https://example.org/minor-planet"],
        "answer": value,
        "same_label_candidates": 1,
        "relation_candidates": 1,
    }
    question, accepted = question_and_aliases(seed)
    assert question.startswith(question_wording)
    assert "numbered minor planet 816 Juliana" in question
    assert accepted == aliases


def test_original_task_id_with_directory_keeps_controls_next_to_the_input(tmp_path):
    task, controls = verified_instruction_task(
        "example",
        {
            "seed_id": "independent-instructions",
            "source_revision": "pinned",
            "screen": "Atlas Brook Cloud Drift Elms Flint Grove Heath Iris Juniper Knoll Lake",
            "capability_category": "count",
            "registered_constraints": ["count:count_increment_word"],
        },
    )
    task = task.model_copy(update={"id": "source/reviewed-task"})
    path = stage_native_input(StoragePath(str(tmp_path)), task, controls)
    assert source_controls(str(path), task) == controls
