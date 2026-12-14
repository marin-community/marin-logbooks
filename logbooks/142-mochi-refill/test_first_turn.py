# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from .first_turn import compare, fingerprint


def test_compare_only_first_call_and_separate_missing_and_different_prompts():
    def call(prompt, answer, reward):
        event = dict(sampling_json='{"seed": null}', outcome=dict(reward=reward))
        generation = dict(prompt_token_ids=prompt, response_token_ids=answer, request_options_json="{}")
        later = dict(generation, response_token_ids=[101])
        row = dict(messages=[dict(generation=v) for v in [None, generation, later]])
        return fingerprint(event, row)

    assert fingerprint({}, dict(messages=[])) is None
    a = call([1], [2], 1)
    b = call([1], [3], 0)
    c = call([4], [2], 1)
    out = compare({"a": a, "b": a, "c": a}, {"a": b, "b": c})
    assert out["matched_calls"] == 2
    assert out["counts"] == dict(
        same_prompt=1, same_sampling=1, same_options=1, same_response=0, higher_in_first=1, different_prompt=1
    )
