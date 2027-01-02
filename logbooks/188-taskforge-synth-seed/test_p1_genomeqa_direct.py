# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise fixed-interval references through the runtime answer extractor."""

import pytest
from p1_1405_author_publish import publish_screened_direct
from p1_decon import CONTROL_COUNT, read, write
from p1_genomeqa_direct import balanced_intervals, interval_question, verified_interval_task
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading import answer_submission, grade_result
from taskcompendium.models import ConversationTrace, GradingAttempt, TextMessage, verifyit_spec
from taskforge.stages.quality import CHOICES
from verifyit.modes.grade_exact import grade_exact_candidate


@pytest.mark.parametrize(
    ("operation", "correct"),
    (
        ("coordinate-conversion", "[4, 13) and [7, 11)"),
        ("annotation-ordering", "X starts first, and Y ends first."),
        ("interval-comparison", "X spans 5 more bases."),
    ),
)
def test_interval_reference_and_closed_form_controls(operation, correct):
    task, controls = verified_interval_task({
        "annotated_intervals": [[5, 13], [8, 11]],
        "operation": operation,
        "mc_key_position": "C",
        "source_revision": "fixture",
        "seed_id": "example",
    }, "example")
    visible = {
        match[1] or match[2]: match[3]
        for match in CHOICES.finditer(task.context.events[-1].content)
    }
    assert len(visible) == 4 and visible["C"] == correct
    spec = verifyit_spec(task.grader)

    observed = []
    for control in controls:
        reply = TextMessage(role="assistant", content=control.candidate.reply)
        attempt = GradingAttempt(ConversationTrace(events=(*task.context.events, reply)))
        submission = answer_submission(task, attempt)
        result = grade_result(spec, grade_exact_candidate(spec, submission.value))
        observed.append(result.reward)

    assert observed == [1.0, 0.0, 0.0, 0.0]


def test_tied_coordinates_have_an_explicit_choice():
    assert interval_question("annotation-ordering", [[5, 13], [5, 11]])[1] == (
        "Both start together, and Y ends first."
    )
    assert interval_question("interval-comparison", [[5, 13], [20, 28]])[1] == "Both features span 9 bases."


def test_unrecorded_strand_direction_is_skipped():
    assert interval_question("strand-interpretation", [[5, 13], [20, 28]]) is None


def test_interval_scale_draws_across_supported_operations():
    operations = [
        "coordinate-conversion", "coordinate-conversion", "strand-interpretation",
        "annotation-ordering", "interval-comparison", "interval-comparison",
    ]
    rows = [{"operation": operation, "seed_id": rank} for rank, operation in enumerate(operations)]
    assert [row["seed_id"] for row in balanced_intervals(rows, 4)] == [3, 0, 4, 1]


def test_interval_publication_records_l1_and_requires_independent_l2(tmp_path, monkeypatch):
    pilot = StoragePath(str(tmp_path))
    output = pilot / "interval-canary"
    slots = [(str(index), str(pilot / f"chat/fixture/{index}/status.json")) for index in range(4)]
    rows = [
        {"workpiece": name, "digest": name, "difficulty": {"band": "TOO_EASY"}, "original_status": status}
        for name, (_, status) in zip(("kept", "lexical-match", "related"), slots[:3], strict=True)
    ]
    write(output / "receipt.json", {
        "runtime": "test", "packet_sha256": FINAL_PACKET_SHA, "family": "genomeqa", "items": rows,
    })

    def screen(_stage, target, index, _references, accepted, *_options):
        assert [row["final_digest"] for row in accepted] == [row["digest"] for row in rows]
        write(index, accepted)
        write(target / "seed-decon-encoder-cpu.json", {"flagged_seed_ids": ["lexical-match"]})
        write(target / "l2-verdicts.json", {
            "kept": {"verdict": "INDEPENDENT"},
            "lexical-match": {"verdict": "INDEPENDENT"},
            "related": {"verdict": "DERIVATIVE"},
        })
        write(target / "l2-receipt.json", dict.fromkeys(
            ("known_positives", "screen_positive_hits", "verified_positive_hits"), CONTROL_COUNT,
        ))
        write(target / "l2-models.json", {"screen": "fixture", "verify": "fixture"})

    published = []
    monkeypatch.setattr("p1_1405_author_publish.run_screen", screen)
    monkeypatch.setattr("p1_1405_author_publish.abandoned_slots", lambda *_: iter(slots))
    monkeypatch.setattr("p1_1405_author_publish.effective_slots", lambda _: {
        slots[0][1]: {"final_digest": "filled-by-another-publisher"},
    })
    monkeypatch.setattr("p1_1405_author_publish.publish_acceptances", lambda _, path, __: published.append(read(path)))

    publish_screened_direct(pilot, output, "test", "genomeqa")

    assert [(item["digest"], item["l1_flag"]) for item in published[0]["items"]] == [
        ("kept", False), ("lexical-match", True),
    ]
    assert {item["original_status"] for item in published[0]["items"]} == {slots[1][1], slots[2][1]}
    assert published[0]["items"][0]["validated_original_status"] == slots[0][1]
    assert published[0]["holdout_declines"] == 1
    monkeypatch.setattr("p1_1405_author_publish.run_screen", lambda *_: pytest.fail("Replayed screening"))
    publish_screened_direct(pilot, output, "test", "genomeqa")
    assert published[1] == published[0]


def test_native_scale_cannot_carry_forward_an_unscreened_canary(tmp_path):
    pilot = StoragePath(str(tmp_path))
    output = pilot / "scale"
    write(output / "receipt.json", {
        "runtime": "test",
        "packet_sha256": FINAL_PACKET_SHA,
        "family": "arc-agi-2",
        "items": [],
        "retained_canary": [{"digest": "workflow-accept-without-holdout"}],
    })

    with pytest.raises(ValueError, match="require independent final holdout receipts"):
        publish_screened_direct(pilot, output, "test", "arc-agi-2")
