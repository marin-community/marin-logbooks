# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral checks for the visible answer boundary and fixed comparison."""

from dataclasses import replace

from experiments.post_training.capabilities172 import budget, hard, thinking
from experiments.post_training.hierarchy163 import edit_study


def test_visible_content_handles_both_server_parsers():
    separated = {"content": "17", "reasoning": "trying 23"}
    tagged = {"content": "<think>trying 23</think>\n17"}
    assert edit_study.separate_response(separated, True) == ("17", "trying 23")
    assert edit_study.separate_response(tagged, True) == ("17", "trying 23")
    assert edit_study.separate_response({"content": "<think>trying 23"}, True)[0] == ""
    assert edit_study.separate_response(tagged, False)[0] == tagged["content"]


def test_thinking_keeps_same_problem_and_generation_budget():
    for task in ("edit", "compute"):
        trial = thinking.panel("heldout", task)[0]
        on = edit_study.request_body(trial, "model")
        off = edit_study.request_body(replace(trial, thinking=False), "model")
        assert on.pop("chat_template_kwargs")["enable_thinking"]
        assert not off.pop("chat_template_kwargs")["enable_thinking"]
        assert on == off


def test_budget_expansion_preserves_the_exact_request_elsewhere():

    base = {t.key: t for t in hard.panel("heldout")}
    for t in budget.panel():
        long_request = edit_study.request_body(t, "model")
        original_request = edit_study.request_body(base[t.key], "model")
        assert long_request.pop("max_tokens") == 4096
        assert original_request.pop("max_tokens") == 1024
        assert long_request == original_request
