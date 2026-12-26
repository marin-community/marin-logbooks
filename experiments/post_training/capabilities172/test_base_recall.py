# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for balanced paired distance prompts."""

from experiments.post_training.capabilities172 import base_recall


def test_distance_prompts_keep_record_content_and_move_only_its_position():
    key, answer = base_recall.cases()[0], "A"
    record = "Archive row one.\nArchive row two."
    prompts = {distance: base_recall.prompt(key, answer, distance, record) for distance in base_recall.DISTANCES}
    target = f"Record: {key}={answer}\n"
    assert all(text.count(target) == 1 for text in prompts.values())
    assert "Example record: DEMO1=A\nQuery: DEMO1\nAnswer: A" in prompts["far"]
    assert "Example record: DEMO2=B\nQuery: DEMO2\nAnswer: B" in prompts["far"]
    assert prompts["short"].count("Archive row") == 0
    assert prompts["near"].index(record) < prompts["near"].index(target)
    assert prompts["far"].index(target) < prompts["far"].index(record)


def test_cases_balance_answers_and_summary_counts_paired_conditions():
    generated = base_recall.cases(count=48)
    assert len(generated) == 48
    rows = {
        f"{key}/{value}/{distance}": {"answer": value, "expected": value}
        for key in generated
        for value in ("A", "B")
        for distance in base_recall.DISTANCES
    }
    assert base_recall.summarize(rows) == {distance: (48, 48) for distance in base_recall.DISTANCES}
    rows["K000/B/far"]["answer"] = "A"
    assert base_recall.summarize(rows)["far"] == (47, 48)
    assert base_recall.paired_both(rows) == {"short+near": 48, "short+far": 47, "near+far": 47}


def test_task_pairs_use_same_long_archive_and_counterfactual_answers():
    rows = {task_id: (text, target) for task_id, text, target in base_recall.tasks(count=1)}
    short = rows["K000/A/short"][0]
    near, far = rows["K000/A/near"][0], rows["K000/A/far"][0]
    assert len(near.split()) > 2048
    assert len(near.split()) == len(far.split())
    assert near.index("Record: K000=A") > near.index("Archived inventory")
    assert far.index("Record: K000=A") < far.index("Archived inventory")
    assert rows["K000/B/short"][0].replace("K000=B", "K000=A") == short
    assert rows["K000/A/short"][1] == "A" and rows["K000/B/short"][1] == "B"
