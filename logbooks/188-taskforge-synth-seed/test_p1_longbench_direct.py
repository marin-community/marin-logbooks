# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections import Counter
from dataclasses import replace

import pytest
from p1_direct_materialization import DirectInput
from p1_grader_probes import PACKET_JUDGE_MODEL
from p1_longbench_direct import (
    MIN_PASSAGE_DISTANCE,
    Observation,
    QuestionDraft,
    UnusableDraft,
    choice_task,
    document_dependent_inputs,
    passage_spans,
)
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading import grade_answer
from taskcompendium.models import ConversationTrace, GradingAttempt, TextMessage
from taskforge.model.workpiece import Submission
from taskforge.stages.quality import read_choices


def test_native_longbench_preserves_source_and_requires_both_observations():
    ridge = "The Ridge site's third\nshipment contained twelve sacks of clay."
    moor = "The Moor site's comparison measurements used the bench scale."
    document = ridge + (" bridge log." * MIN_PASSAGE_DISTANCE) + " " + moor
    first = Observation(
        supported="Ridge site carried clay", alternative="Ridge site carried slag",
        passage=1,
        explanation="The third shipment manifest identifies clay at Ridge.",
    )
    second = Observation(
        supported="Moor site used a bench scale", alternative="Moor site used a platform scale",
        passage=len(passage_spans(document)),
        explanation="The measurement notes identify the bench scale at Moor.",
    )
    draft = QuestionDraft(question="Which account matches the Ridge and Moor records?", first=first, second=second)
    source = {"text": document, "seed_id": "document", "source_revision": "fixture"}
    built = choice_task(source, draft, "C")
    assert built is not None
    task, controls = built
    assert task.context.events[0].content == document
    choices = read_choices(task)
    assert choices is not None and choices.key == "C"
    clauses = [entry.rstrip(".").split(". ") for _, entry in choices.entries]
    assert Counter(left for left, _ in clauses) == {first.supported: 2, first.alternative: 2}
    assert Counter(right for _, right in clauses) == {second.supported: 2, second.alternative: 2}
    grades = []
    for control in controls:
        trace = ConversationTrace(events=(
            *task.context.events, TextMessage(role="assistant", content=control.candidate.reply),
        ))
        grades.append(grade_answer(task, GradingAttempt(trace)).reward)
    assert grades == [1, 0, 0]
    with pytest.raises(UnusableDraft, match="unknown_source_passage"):
        choice_task({**source, "text": ridge}, draft, "C")
    with pytest.raises(UnusableDraft, match="passages_too_close"):
        choice_task(source, draft.model_copy(update={"second": second.model_copy(update={"passage": 2})}), "C")
    with pytest.raises(UnusableDraft, match="visible_source_cue"):
        choice_task({**source, "text": document + "\nYou will be graded on the official key."}, draft, "C")


@pytest.mark.asyncio
async def test_native_longbench_stages_only_digests_that_pass_real_document_free_controls(tmp_path, monkeypatch):
    document = "A first site uses a balance." + (" bridge log." * MIN_PASSAGE_DISTANCE) + " The last site uses a ruler."
    draft = QuestionDraft(
        question="Which measurements do the two sites use?",
        first=Observation(
            supported="Uses a balance", alternative="Uses a clock", passage=1, explanation="First entry.",
        ),
        second=Observation(
            supported="Uses a ruler", alternative="Uses a tape", passage=len(passage_spans(document)),
            explanation="Last entry.",
        ),
    )
    task, controls = choice_task({"text": document, "seed_id": "document", "source_revision": "fixture"}, draft, "C")
    seed = tmp_path / "source.json"
    seed.write_text(json.dumps({"document": document}))
    output = StoragePath(str(tmp_path))
    kept = DirectInput("a", "available-a", "a", "available-a", str(seed), "fixture", "fixture", task, controls)
    guessed = replace(kept, key="b", task=task.model_copy(update={"id": "guessed"}))
    measured = []

    async def measure(candidate, source, digest):
        assert source == document
        measured.append(digest)
        choices = list("CCCAB" if candidate.id == "guessed" else "CCABD")
        return {
            "submission_sha256": digest, "model": PACKET_JUDGE_MODEL, "provider": "Together",
            "status": "graded", "choices": choices, "trials": 5, "correct": choices.count("C"),
        }

    monkeypatch.setattr("p1_longbench_direct.measure_document_free", measure)
    assert await document_dependent_inputs([kept, guessed], output) == [kept]
    assert await document_dependent_inputs([kept, guessed], output) == [kept]
    assert measured == [Submission(item.task, controls, "").digest for item in (kept, guessed)]
