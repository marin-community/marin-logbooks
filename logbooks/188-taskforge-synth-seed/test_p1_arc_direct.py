# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from p1_arc_cue_revalidation import combine
from p1_arc_direct import verified_grid_task
from p1_decon import write
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading import grade_answer
from taskcompendium.grading_result import Outcome
from taskcompendium.models import ConversationTrace, GradingAttempt, TextMessage

SOURCE = {"source_revision": "fixture", "seed_id": "fresh-grid", "rule_class": "GEOMETRIC_TRANSFORM"}


def test_direct_arc_uses_exact_grid_and_rejects_the_controls():
    source = {
        **SOURCE,
        "train": [
            {"input": [[0, 0, 1], [1, 1, 0]], "output": [[1, 1, 0], [0, 0, 1]]},
            {"input": [[0, 1, 1], [0, 1, 0]], "output": [[1, 0, 0], [1, 0, 1]]},
            {"input": [[0, 0, 0], [0, 1, 0]], "output": [[1, 1, 1], [1, 0, 1]]},
        ],
        "test": [[1, 0, 0], [0, 0, 0]],
        "answer": [[0, 1, 1], [1, 1, 1]],
    }
    result = verified_grid_task("fresh", source)
    assert result is not None
    task, controls = result
    prompt = task.context.events[0].content
    expected_grids = [grid for pair in source["train"] for grid in (pair["input"], pair["output"])]
    labels = ("Input: ", "Output: ", "Last input: ")
    assert [json.loads(line.partition(": ")[2]) for line in prompt.splitlines() if line.startswith(labels)] == [
        *expected_grids, source["test"],
    ]
    assert "competition" not in prompt and "test input" not in prompt.lower()
    results = []
    for row in controls:
        trace = ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=row.candidate.reply)))
        results.append(grade_answer(task, GradingAttempt(trace)))
    assert [result.status for result in results] == [Outcome.GRADED] * 3 + [Outcome.SUBMISSION_FAILURE]
    assert [result.reward for result in results] == [1.0, 0.0, 0.0, 0.0]
    assert verified_grid_task("wrong", {**source, "answer": source["test"]}) is None


def test_incompatible_arc_witnesses_withhold_the_task():
    source = {
        **SOURCE,
        "train": [
            {"input": [[0, 1], [1, 0]], "output": [[0, 1], [1, 0]]},
            {"input": [[1, 0], [0, 1]], "output": [[1, 0], [0, 1]]},
        ],
        "test": [[1, 0], [0, 0]],
        "answer": [[1, 0], [0, 0]],
    }
    assert verified_grid_task("ambiguous", source) is None


def test_arc_revision_manifest_requires_exact_original_scope(tmp_path):
    first = StoragePath(str(tmp_path / "first"))
    replay = StoragePath(str(tmp_path / "replay"))
    pins = {"runtime": "pinned-runtime", "packet_sha256": FINAL_PACKET_SHA}
    write(first / "review-scope.json", {
        **pins, "affected": ["original-one", "original-two"], "cannot_rebuild_exactly": [],
    })
    for output, prior in ((first, "original-one"), (replay, "original-two")):
        write(output / "final-digest-screen/revision-receipt.json", {
            **pins, "items": [{"reviewed_digest": prior, "l2_verdict": "INDEPENDENT"}],
        })
    with pytest.raises(ValueError, match="do not cover"):
        combine([first], pins["runtime"])
    combined = combine([first, replay], pins["runtime"])
    assert [row["reviewed_digest"] for row in combined["items"]] == ["original-one", "original-two"]
    assert len({row["sha256"] for row in combined["source_receipts"]}) == 2
    with pytest.raises(ValueError, match="duplicated"):
        combine([first, replay, replay], pins["runtime"])
