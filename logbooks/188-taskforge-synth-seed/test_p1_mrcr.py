# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from random import Random

import p1_mrcr
import pytest
from p1_quality import prompt_findings
from taskcompendium.grading import grade_answer
from taskcompendium.models import ConversationTrace, EnvironmentRequirements, GradingAttempt, TextMessage
from taskforge.stages.quality_replay import replay_candidates
from taskforge.stages.recall import recall_reference


class WordTokenizer:
    def encode(self, text, *, add_special_tokens):
        return text.split()


def test_writer_interleaves_similar_requests_and_preserves_the_selected_reply(monkeypatch) -> None:
    monkeypatch.setattr(p1_mrcr, "BANDS", (4096,))
    row = {
        "source_url": "https://example.com/pinned",
        "source_revision": "v1",
        "seed_id": "test-seed",
        "title": "Topic seed",
        "license": "cc0-1.0",
        "license_receipt": "test license",
        "category": "dialogue",
        "seed_qualification": {"sha256": "demo"},
        "text": "topic cue",
    }
    needles = [
        {"format": "short story", "topic": "railway stations", "brief": brief, "reply": reply}
        for brief, reply in (
            ("Set it at night.", "A quiet train passed the station."),
            ("Set it at noon.", "The ticket clerk opened the shutters."),
        )
    ]
    distractors = [
        {"format": form, "topic": topic, "brief": "Describe a morning.", "reply": (word + " ") * 1400}
        for form, topic, word in (
            ("travel diary", "railway stations", "station"),
            ("short story", "ferries", "river"),
            ("letter", "railway stations", "train"),
        )
    ]
    cue = {**distractors[0], "reply": "This is a benchmark. " + distractors[0]["reply"]}
    dialogue = {"topic": "railway stations", "format": "short story", "turns": [*needles, *distractors]}
    with_cue = {**dialogue, "turns": [cue, *dialogue["turns"]]}
    record = p1_mrcr.transcript(row, 0, WordTokenizer(), Random(5), with_cue)
    assert record is not None
    assert record == p1_mrcr.transcript(row, 0, WordTokenizer(), Random(5), dialogue)
    assert len(record["transcript"]) == 11
    assert record["answer"] != record["wrong_needle"]
    assert record["answer"] == record["nonce"] + record["missing_nonce"]
    assert record["transcript"][-1]["content"].endswith("output nothing else.")
    task, controls = p1_mrcr.verified_recall_task("1", record)
    assert task.environment_requirements == EnvironmentRequirements()
    turns = tuple(TextMessage.model_validate(message) for message in record["transcript"])
    assert task.context.events == turns
    reference = recall_reference(task)
    assert reference is not None
    assert reference.prefix + reference.reply == record["answer"]
    assert reference.prefix + reference.other_reply == record["wrong_needle"]
    assert not prompt_findings(task, "mrcr")
    replies = [control.candidate.reply for control in controls]
    replies.append(next(probe.reply for probe in replay_candidates(task) if probe.name == "blind_template"))
    rewards = []
    for reply in replies:
        trace = ConversationTrace(events=(*turns, TextMessage(role="assistant", content=reply)))
        rewards.append(grade_answer(task, GradingAttempt(trace)).reward)
    assert rewards == [1.0, 0.0, 0.0, 0.0]

    changed = [{**record["transcript"][0], "content": "A changed request."}, *record["transcript"][1:]]
    with pytest.raises(ValueError, match="screened recall transcript changed"):
        p1_mrcr.verified_recall_task("1", {**record, "transcript": changed})
