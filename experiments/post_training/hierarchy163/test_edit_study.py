# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Safeguards for first-answer and sampling measurements."""

import json

import pytest

from experiments.post_training.hierarchy163.edit_study import Trial, fingerprint, load_rows, request_body, trials


def test_reversed_recognition_and_truncation():
    trial = trials("dev", ("choose_ab",))[0]
    reverse = Trial(trial.case, "choose_ba")
    assert trial.score("A", "stop")["correct"]
    assert not reverse.score("A", "stop")["correct"]
    assert reverse.score("B", "stop")["correct"]
    assert not reverse.score("B", "length")["correct"]
    assert trial.messages()[0]["content"].split("A. ")[-1].startswith(trial.case.expected)
    assert reverse.messages()[0]["content"].split("A. ")[-1].startswith(trial.case.distractor)


def test_sampling_seeds_and_first_answer_integrity(tmp_path):
    panel = trials("dev", ("explore",))
    assert len(panel) == len({request_body(t, "snow")["seed"] for t in panel}) == 1536
    assert {t.case.variant for t in panel} == {"conflict"}
    trial = panel[0]
    answer = json.dumps(json.loads(trial.case.distractor), indent=2)
    row = dict(
        key=trial.key,
        request_sha256=fingerprint(request_body(trial, "snow")),
        answer=answer,
        finish="stop",
        scores=trial.score(answer, "stop"),
    )
    assert row["scores"]["followed_distractor"] and not row["scores"]["correct"]
    file = tmp_path / "scores.jsonl"
    file.write_text(json.dumps(row) + "\n")
    assert len(load_rows(file, panel, "snow")) == 1
    with pytest.raises(ValueError, match="mismatched"):
        load_rows(file, panel, "other")
    file.write_text(file.read_text() * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        load_rows(file, panel, "snow")


def test_no_oracle_on_heldout():
    with pytest.raises(ValueError, match="development-only"):
        trials("heldout", ("plain", "exact"))
