# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import agreement


def reply(answer, tokens, finish="stop"):
    return dict(
        answer=answer,
        finish_reason=finish,
        flags=dict(unclosed_think=False),
        usage=dict(prompt_tokens=20, completion_tokens=tokens),
    )


def test_identical_valid_answers_skip_third_but_not_second_charge():
    row, calls = agreement.select(reply("42", 7), reply(" 42", 11), reply("43", 29))
    assert row["answer"] == "42"
    assert calls == 2
    assert row["usage"] == dict(prompt_tokens=40, completion_tokens=18)


def test_truncated_match_cannot_outvote_the_first_complete_answer():
    row, calls = agreement.select(reply("42", 7, "length"), reply("43", 11), reply("42", 29))
    assert row["answer"] == "43"
    assert calls == 3
    assert row["usage"] == dict(prompt_tokens=60, completion_tokens=47)


def test_edits_are_never_spliced_across_replies():
    a, b, c = reply("a|1", 5), reply("b|1", 4), reply("b|2", 8)
    assert agreement.select(a, b, c)[0]["answer"] == "a|1"
    assert agreement.select(a, b, b)[0]["answer"] == "b|1"
