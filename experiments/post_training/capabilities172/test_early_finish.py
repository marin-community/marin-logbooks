# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from . import early_finish, release_meter


def test_forced_close_does_not_look_ahead_to_a_natural_close():
    prefix = [release_meter.START_THINK] + [42] * early_finish.BUDGET
    natural = early_finish.intervened_prefix([*prefix, release_meter.END_THINK, 7])
    longer = early_finish.intervened_prefix([*prefix, 8, 9, release_meter.END_THINK, 3])
    assert natural == longer == [*prefix, release_meter.END_THINK]
    usage = release_meter.count_output([*longer, 11, 12], "stop")
    assert usage.generated == early_finish.BUDGET + 4
    assert usage.reasoning == early_finish.BUDGET
    assert not usage.unclosed and not usage.malformed


def test_early_close_preserves_answer_even_if_the_answer_runs_past_the_budget():
    output = [release_meter.START_THINK, 31, release_meter.END_THINK] + [19] * early_finish.BUDGET
    assert early_finish.intervened_prefix(output) is None


def test_nested_prefix_cannot_be_repaired_with_one_close():
    with pytest.raises(ValueError, match="nested"):
        early_finish.intervened_prefix([release_meter.START_THINK] * 2 + [41] * early_finish.BUDGET)


def test_paired_prompts_share_question_and_seed_without_the_label():
    rows = [
        dict(subject="intermediate", question="Find the roots.", target="private"),
        dict(subject="counting", question="Count the pairs.", target="withheld"),
    ]
    options = early_finish.packet(rows)["options"]
    assert options[0]["seed"] != options[1]["seed"]
    for i, row in enumerate(rows):
        native, direct = options[i], options[i + len(rows)]
        assert native["messages"][0]["content"].startswith(row["question"])
        assert row["target"] not in str(native)
        assert native["chat_template_kwargs"]["enable_thinking"]
        assert direct == {**native, "chat_template_kwargs": {"enable_thinking": False}}
