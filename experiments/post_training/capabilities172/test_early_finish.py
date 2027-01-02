# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from . import early_finish, early_finish_report, native_yield, practice_report, release_meter, release_practice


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


@pytest.mark.parametrize(
    "retained,suffix,generated,reasoning",
    [
        ([release_meter.START_THINK, 5, 6], [7, release_meter.END_THINK, 99], 6, 3),
        ([release_meter.START_THINK, 5, 6, release_meter.END_THINK], [99], 5, 2),
    ],
)
def test_reconstructed_cost_includes_retained_tokens_and_forced_marker(retained, suffix, generated, reasoning):
    prompt = [55, 56]
    options = {"prompt": prompt + retained, "max_tokens": 20}
    choice = {"prompt_token_ids": prompt + retained, "token_ids": suffix, "finish_reason": "stop"}
    response = {"choices": [choice], "usage": {"prompt_tokens": len(prompt + retained)}}
    tokens, finish = early_finish_report.reconstruct(prompt, options, response)
    usage = release_meter.count_output(tokens, finish)
    assert (usage.generated, usage.reasoning, usage.unclosed, usage.malformed) == (generated, reasoning, 0, 0)
    with pytest.raises(ValueError, match="Original prompt"):
        early_finish_report.reconstruct([56, 55], options, response)


def test_comparison_charges_all_attempts_and_separates_joint_success_cost():
    short = release_meter.count_output([99], "stop")
    long = release_meter.count_output([release_meter.START_THINK, 55, release_meter.END_THINK, 99], "stop")
    native = [practice_report.Result(ok, False, 10, long) for ok in (True, True, False)]
    direct = [practice_report.Result(ok, False, 12, short) for ok in (True, False, True)]
    arms = {"native": native, "direct": direct}
    results = early_finish_report.comparison(arms, [0, 1, 2])
    pair = results["pairs"]["native-direct"]
    assert (pair["gained"], pair["lost"]) == (1, 1)
    assert results["arms"]["native"]["generated"] == 12
    assert pair["joint"]["native"]["generated"] == 4
    assert pair["joint"]["direct"]["generated"] == 1
    continued = early_finish_report.comparison(arms, [1, 2])
    assert continued["pairs"]["native-direct"]["joint"]["native"]["generated"] == 0


def test_hindsight_prices_distinct_questions_and_excludes_invalid_shortcuts():
    def result(n, correct=True):
        return practice_report.Result(correct, False, 10, release_meter.count_output([77] * n, "stop"))

    malformed = practice_report.Result(True, False, 10, release_meter.count_output([release_meter.END_THINK], "stop"))
    arms = {
        "native": [result(15), result(9), result(6, False)],
        "resumed": [result(2, False), result(2, False), result(2, False)],
        "forced": [result(4), result(5), result(3, False)],
        "direct": [result(3), malformed, result(8)],
    }
    bounds = early_finish_report.hindsight(arms)
    assert bounds["all"]["minimum_at_target"] == 6
    assert bounds["all_clean"]["minimum_at_target"] == 10
    assert bounds["all_clean"]["free_failures"] == 8
    assert bounds["all_clean"]["max_correct_in_budget"] == 2
    assert bounds["thinking_clean"]["minimum_at_target"] == 11
    assert bounds["thinking_clean"]["max_correct_in_budget"] == 1
    for column in arms.values():
        column[2] = malformed
    arms["native"][2] = practice_report.Result(False, False, 10, malformed.usage)
    missing = early_finish_report.hindsight(arms)["all_clean"]
    assert missing["missing"] == 1 and missing["minimum_at_target"] is None
    assert missing["free_failures"] == 8


def test_native_yield_counts_new_questions_once_and_charges_all_attempts():
    def reply(size, correct=True):
        ids = [release_meter.START_THINK] + [11] * (size - 3) + [release_meter.END_THINK, 99]
        return practice_report.Result(correct, False, 12, release_meter.count_output(ids, "stop"))

    bad = [release_meter.START_THINK, 11, release_meter.END_THINK, release_meter.END_THINK, 99]
    malformed = practice_report.Result(True, False, 12, release_meter.count_output(bad, "stop"))
    first = [reply(512), reply(513), malformed, reply(400, False)]
    second = [reply(500), reply(480), reply(1025), reply(1024)]
    result = native_yield.coverage([first, second])
    assert result["added"] == {512: [1, 1], 1024: [2, 1], 1302: [2, 2]}
    assert result["generated"] == [1430, 3029]
