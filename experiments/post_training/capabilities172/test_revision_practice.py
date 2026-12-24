# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay both reference choices from the printed training histories."""

import re
from collections import Counter

from experiments.post_training.capabilities172 import revision_practice as revision
from experiments.post_training.capabilities172 import sequence_practice as sequence


def test_matched_revisions_replay_visible_histories_and_balance_factors():
    identifiers = set()
    histories = set()
    categories: Counter[tuple[str, str | tuple[str, ...], str]] = Counter()
    guides = Counter()
    joint = Counter()
    for block in range(32):
        per_block = Counter()
        for index in range(16):
            base = sequence.example(172002, block, index, sequence.Treatment.RECALL)
            review = revision.example(172002, block, index, revision.Treatment.REVIEW)
            guided = revision.example(172002, block, index, revision.Treatment.GUIDED)
            assert review.case_id not in identifiers
            identifiers.add(review.case_id)
            assert repr(review.messages) not in histories
            histories.add(repr(review.messages))
            assert review.messages[:5] == guided.messages[:5] == base.messages
            assert review.messages[5] == guided.messages[5]
            assert review.expected == guided.expected == base.expected
            assert [m["role"] for m in review.messages] == [
                "user",
                "assistant",
                "user",
                "assistant",
                "user",
                "assistant",
                "user",
            ]
            first, second, request = (review.messages[i]["content"] for i in (0, 2, 4))
            initial = re.search(r"use (\d+) (.*?) and (\d+) (.*?)\. There are also (\d+) ", first)
            initial_a, name_a, initial_b, name_b, fixed = initial.groups()
            updated = re.search(r"Change to (\d+) (.*?) and (\d+) (.*?)\.", second)
            current_a, current_name_a, current_b, current_name_b = updated.groups()
            assert (name_a, name_b) == (current_name_a, current_name_b)
            initial_values = (int(initial_a), int(initial_b))
            current_values = (int(current_a), int(current_b))
            operations = re.findall(
                r"Start from the (initial|most recent) number of (.*?) and (add|subtract) (\d+)\.", request
            )
            assert len(operations) == 2
            assert (operations[0][1], operations[1][1]) == (name_a, name_b)
            values = []
            for position, (source, _, action, amount) in enumerate(operations):
                selected = current_values[position] if source == "most recent" else initial_values[position]
                alternative = initial_values[position] if source == "most recent" else current_values[position]
                change = int(amount) * (1 if action == "add" else -1)
                values.append((selected + change, alternative + change))
            correct = sum([values[1][0]] * values[0][0]) + int(fixed)
            wrong_a = sum([values[1][0]] * values[0][1]) + int(fixed)
            wrong_b = sum([values[1][1]] * values[0][0]) + int(fixed)
            assert int(review.expected) == correct
            assert len({correct, wrong_a, wrong_b}) == 3
            draft = int(review.messages[5]["content"])
            assert draft in (correct, wrong_a, wrong_b)
            label = "correct" if draft == correct else ("first" if draft == wrong_a else "second")
            per_block[label] += 1
            sources = tuple(op[0] for op in operations)
            signs = tuple(op[2] for op in operations)
            categories["domain", review.domain, label] += 1
            categories["source", sources, label] += 1
            categories["sign", signs, label] += 1
            plain, guided_text = review.messages[6]["content"], guided.messages[6]["content"]
            assert guided_text.startswith(plain + " ")
            suffix = guided_text.removeprefix(plain + " ")
            guides[label, suffix] += 1
            joint[review.domain, sources, signs, suffix, label] += 1
        assert per_block == {"correct": 8, "first": 4, "second": 4}
    assert len(identifiers) == len(histories) == 512
    for kind in ("domain", "source", "sign"):
        groups = {group for axis, group, _ in categories if axis == kind}
        assert len(groups) == 4
        for group in groups:
            assert categories[kind, group, "correct"] == 64
            assert categories[kind, group, "first"] == categories[kind, group, "second"] == 32
    assert sorted(guides.values()) == [64, 64, 64, 64, 128, 128]
    assert len(joint) == 4 * 4 * 4 * 2 * 3
    assert all(count == (2 if key[-1] == "correct" else 1) for key, count in joint.items())


def test_same_treatment_is_deterministic_and_uses_no_draft_verdict():
    example = revision.example(1, 0, 0, revision.Treatment.REVIEW)
    assert example == revision.example(1, 0, 0, revision.Treatment.REVIEW)
    prompts = {
        revision.example(1, block, index, revision.Treatment.REVIEW).messages[-1]["content"]
        for block in range(32)
        for index in range(16)
    }
    assert len(prompts) == 1
