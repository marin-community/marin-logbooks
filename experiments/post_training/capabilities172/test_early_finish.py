# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from . import early_finish, release_meter, release_practice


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


def test_continuations_use_identical_prefixes_and_seeds_and_charge_the_close(tmp_path):

    rows = [dict(subject="counting", question=q, target="unused") for q in ("First", "Second")]
    prompts = [[45, 46], [47, 48]]
    (tmp_path / "panel.json").write_text(json.dumps(rows))
    (tmp_path / "prompt_ids.json").write_text(json.dumps(prompts))
    (tmp_path / "release").mkdir()
    prefix = [release_meter.START_THINK] + [66] * early_finish.BUDGET
    completions = [[release_meter.START_THINK, 1, release_meter.END_THINK], [*prefix, 99, release_meter.END_THINK]]
    for i, tokens in enumerate(completions):
        source = early_finish.packet(rows)["options"][i]
        response = dict(prompt_token_ids=prompts[i], choices=[dict(token_ids=tokens)])
        record = dict(index=i, request=release_practice.request_hash(source), response=response)
        (tmp_path / "release" / f"{i}.json").write_text(json.dumps(record))
    packet = early_finish.continuations(tmp_path)
    resumed, forced = packet["options"]
    assert packet["indices"] == [1, 1] and packet["groups"] == {"counting": 2}
    assert resumed["prompt"] == [47, 48, *prefix]
    assert forced["prompt"] == [*resumed["prompt"], release_meter.END_THINK]
    assert forced["max_tokens"] + 1 == resumed["max_tokens"] == release_practice.MAX_TOKENS - len(prefix)
    assert forced["seed"] == resumed["seed"] == early_finish.RESUME_SEED + 1
    choice = dict(prompt_token_ids=resumed["prompt"], token_ids=[9])
    actual = dict(choices=[choice], usage=dict(prompt_tokens=len(resumed["prompt"])))
    release_practice.check_continuation(resumed, actual)
    with pytest.raises(ValueError, match="prefix mismatch"):
        release_practice.check_continuation(forced, actual)
