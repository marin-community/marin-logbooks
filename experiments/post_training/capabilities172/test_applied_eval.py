# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check that the accuracy report separates wrong numbers from unfinished answers."""

from experiments.post_training.capabilities172 import applied, applied_eval


def test_last_number_or_partial_string_never_counts_for_direct_request():
    cases = applied.cases("dev")[:5]
    rows = {}
    for c, (text, finish, missing_close) in zip(
        cases,
        [
            (" {}\n", "stop", False),
            ("{}", "length", False),
            ("{}", "stop", True),
            ("Total: {}", "stop", False),
            ("-1", "stop", False),
        ],
        strict=True,
    ):
        rows[c.case_id] = {
            "answer": text.format(c.answer),
            "finish_reason": finish,
            "flags": {"unclosed_think": missing_close},
            "usage": {"prompt_tokens": 126, "completion_tokens": 45},
        }
    graded, reasons = applied_eval.scores(cases, rows)
    assert [o.correct for o in graded] == [True, False, False, False, False]
    assert reasons == {"correct": 1, "unfinished": 2, "other_format": 1, "wrong_number": 1}
