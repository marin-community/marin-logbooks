# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter

import pytest
from p1_longbench_direct import MIN_PASSAGE_DISTANCE, Observation, QuestionDraft, UnusableDraft, choice_task, passage_spans
from taskcompendium.grading import grade_answer
from taskcompendium.models import ConversationTrace, GradingAttempt, TextMessage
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
