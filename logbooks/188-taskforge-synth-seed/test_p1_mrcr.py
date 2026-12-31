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
    briefs = [p1_mrcr.dialogue_brief("Merewick Market", 0, slot) for slot in range(5)]
    needles = [
        {"format": "short story", "topic": "railway stations", "brief": briefs[slot], "reply": reply}
        for slot, reply in enumerate(
            (
                ("station " * 840 + "A red train passed.").strip(),
                ("station " * 840 + "A blue train passed.").strip(),
            )
        )
    ]
    distractors = [
        {"format": form, "topic": topic, "brief": briefs[slot], "reply": (word + " ") * length}
        for slot, (form, topic, word, length) in enumerate(
            (
                ("travel diary", "railway stations", "station", 840),
                ("short story", "ferries", "river", 845),
                ("letter", "railway stations", "train", 850),
            ),
            start=2,
        )
    ]
    cue = {**distractors[0], "reply": "This is a benchmark. " + distractors[0]["reply"]}
    dialogue = {"topic": "railway stations", "format": "short story", "turns": [*needles, *distractors]}
    with_cue = {**dialogue, "turns": [cue, *dialogue["turns"]]}
    record = p1_mrcr.transcript(row, 0, WordTokenizer(), Random(5), with_cue)
    assert record is not None
    assert record == p1_mrcr.transcript(row, 0, WordTokenizer(), Random(5), dialogue)
    assert len(record["transcript"]) == 11
    assert record["dialogue_similarity"]["sibling_similarity_median"] > 0.99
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

    monkeypatch.setattr(p1_mrcr, "BANDS", (3300,))
    short = {**needles[0], "reply": "One train passed."}
    mixed_lengths = {**dialogue, "turns": [short, needles[1], *distractors]}
    record = p1_mrcr.transcript(row, 0, WordTokenizer(), Random(5), mixed_lengths)
    assert record is not None
    assert record["missing_nonce"] == needles[1]["reply"]


def test_recall_rejects_short_targets_and_distinct_request_templates() -> None:
    brief = p1_mrcr.dialogue_brief("Merewick Market", 0, 0)
    needles = [{"brief": brief, "reply": "train " * 150}, {"brief": brief, "reply": "station " * 160}]
    distractors = [{"brief": brief, "reply": "ferry " * 840}, {"brief": brief, "reply": "ship " * 850}]
    assert p1_mrcr.dialogue_similarity(needles, distractors) is None
    for needle in needles:
        needle["reply"] = "station " * 845
        needle["brief"] = "Write about a different perspective."
    assert p1_mrcr.dialogue_similarity(needles, distractors) is None
