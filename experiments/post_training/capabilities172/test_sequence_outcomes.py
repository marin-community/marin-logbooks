# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import sequence_outcomes as analysis


def test_identical_stale_totals_require_a_normal_stop_even_when_a_capped_reply_earns_reward():
    item = next(iter(analysis.exercises("recall").values()))
    replies = [
        {"finish": finish, "visible": visible, "native_reward": reward, "response_tokens": length}
        for finish, visible, reward, length in [
            ("length", item.question.answer, 1, 1024),
            ("stop", item.choices.wrong_both, 0, 52),
            ("stop", item.choices.wrong_a + "\n", 0, 88),
            ("stop", "Total " + item.choices.wrong_b, 0, 99),
        ]
    ]
    counts = analysis.outcomes(item, replies)
    assert counts["mixed_reward"] == 1 and counts["sampled"] == 0
    assert counts["length"] == counts["wrong_both"] == counts["wrong_first_factor"] == counts["other"] == 1
    assert counts["response_tokens"] == 1263


def test_a_review_can_repair_or_repeat_the_exact_draft_error():
    items = analysis.exercises("guided").values()
    item = next(i for i in items if i.draft == i.choices.wrong_b)
    replies = [
        {
            "finish": "stop",
            "visible": visible,
            "native_reward": int(visible == item.question.answer),
            "response_tokens": 34,
        }
        for visible in (item.draft, item.question.answer, item.choices.wrong_a, item.draft)
    ]
    result = analysis.outcomes(item, replies)
    assert result["wrong_second_factor"] == 2
    assert result["correct"] == result["wrong_first_factor"] == result["sampled"] == 1


def test_mixed_reward_can_supply_no_finished_error():
    item = next(iter(analysis.exercises("recall").values()))
    good = {"finish": "stop", "visible": item.question.answer, "native_reward": 1, "response_tokens": 32}
    capped = {"finish": "length", "visible": "", "native_reward": 0, "response_tokens": 1024}
    rows = [good, capped, capped, good]
    assert analysis.outcomes(item, rows)["mixed_only_length_failures"] == 1
    rows[1] = dict(capped, finish="stop", visible=item.choices.wrong_both)
    assert analysis.outcomes(item, rows)["mixed_only_length_failures"] == 0
