# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from hashlib import sha256

import pytest
from p1_longbench_blind import question_only
from p1_round_seven import blind_admitted, checked_oracle_receipt


def test_blind_extractor_keeps_the_stem_and_options_without_the_document():
    source = "The first chapter lists the documents and keys and explains how staff track them each week."
    stem = "Which option describes the archive?"
    options = "A. Monday\nB. Tuesday\nC. Wednesday\nD. Thursday"
    assert question_only(f"Document\n\n{source}\n\n{stem}\n\n{options}", source) == f"{stem}\n\n{options}"
    with pytest.raises(ValueError, match="Cannot isolate"):
        question_only(f"Which time? {source}\n\n{options}", source)
    with pytest.raises(ValueError, match="options that reproduce the source"):
        question_only(f"{source}\n\n{stem}\n\n{options.replace('Monday', source)}", source)


def test_blind_admission_requires_five_valid_answers_and_at_most_two_correct():
    receipt = {"status": "graded", "trials": 5, "choices": ["A", "B", "A", "D", "C"], "correct": 2}
    assert blind_admitted(receipt)
    assert not blind_admitted({**receipt, "correct": 3})
    assert not blind_admitted({**receipt, "choices": ["A", "B", "C", "D", None]})


def test_oracle_replays_use_exact_reference_and_show_every_failure():
    row = {"oracle_files": {"solution/answer.txt": "Exact reference."}}
    digest = sha256(b"Exact reference.").hexdigest()
    positive = {"status": "graded", "reward": 1.0, "reply_sha256": digest}
    attempts = [positive] * 4 + [{**positive, "reward": 0.0}]
    oracle = checked_oracle_receipt({"oracle_replays": attempts}, row)
    assert (oracle["passed"], oracle["trials"], oracle["minimum"]) == (4, 5, 4)
    attempts[-1] = {**positive, "reply_sha256": sha256(b"Other positive control.").hexdigest()}
    with pytest.raises(ValueError, match="exact reviewed reference"):
        checked_oracle_receipt({"oracle_replays": attempts}, row)
