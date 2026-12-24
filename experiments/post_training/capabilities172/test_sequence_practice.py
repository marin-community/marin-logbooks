# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Solve the printed histories independently of the training generator."""

import re
from collections import Counter

from experiments.post_training.capabilities172 import audit, materialize
from experiments.post_training.capabilities172 import sequence_practice as sequence


def test_paired_examples_preserve_history_and_solve_rendered_operations():
    ids = set()
    for block in range(32):
        factors = Counter()
        for index in range(16):
            recall = sequence.example(172002, block, index, sequence.Treatment.RECALL)
            restated = sequence.example(172002, block, index, sequence.Treatment.RESTATED)
            assert recall.case_id not in ids
            ids.add(recall.case_id)
            assert recall.messages[:4] == restated.messages[:4]
            assert recall.expected == restated.expected
            first, first_answer, second, second_answer, final = [m["content"] for m in recall.messages]
            assert [m["role"] for m in recall.messages] == ["user", "assistant", "user", "assistant", "user"]
            match = re.search(r"use (\d+) (.*?) and (\d+) (.*?)\. There are also (\d+) (.*?),", first)
            first_a, name_a, first_b, name_b, fixed, _ = match.groups()
            first_a, first_b, fixed = int(first_a), int(first_b), int(fixed)
            second_match = re.search(r"Change to (\d+) (.*?) and (\d+) (.*?)\.", second)
            current_a, second_name_a, current_b, second_name_b = second_match.groups()
            current_a, current_b = int(current_a), int(current_b)
            assert (name_a, name_b) == (second_name_a, second_name_b)
            assert first_a != current_a and first_b != current_b
            assert int(first_answer) == sum([first_b] * first_a) + fixed
            assert int(second_answer) == sum([current_b] * current_a) + fixed
            operations = re.findall(
                r"Start from the (initial|most recent) number of (.*?) and (add|subtract) (\d+)\.", final
            )
            assert len(operations) == 2
            (source_a, final_name_a, op_a, amount_a), (source_b, final_name_b, op_b, amount_b) = operations
            assert (name_a, name_b) == (final_name_a, final_name_b)
            selected_a = first_a if source_a == "initial" else current_a
            selected_b = first_b if source_b == "initial" else current_b
            a = selected_a + int(amount_a) * (1 if op_a == "add" else -1)
            b = selected_b + int(amount_b) * (1 if op_b == "add" else -1)
            assert a > 0 and b > 0
            assert int(recall.expected) == sum([b] * a) + fixed
            prefix = (
                f"The {source_a} number of {name_a} was {selected_a}. "
                f"The {source_b} number of {name_b} was {selected_b}. "
            )
            assert restated.messages[-1]["content"] == prefix + final
            alternatives = {
                (x + int(amount_a) * (1 if op_a == "add" else -1)) * (y + int(amount_b) * (1 if op_b == "add" else -1))
                + fixed
                for x in (first_a, current_a)
                for y in (first_b, current_b)
            }
            assert len(alternatives) == 4
            choices = sequence.with_foils(172002, block, index, sequence.Treatment.RECALL)
            assert choices.sources == (source_a, source_b)
            assert {int(t) for t in (choices.wrong_a, choices.wrong_b, choices.wrong_both)} == alternatives - {
                int(recall.expected)
            }
            assert int(choices.wrong_a) == (a + first_a + current_a - 2 * selected_a) * b + fixed
            assert int(choices.wrong_b) == a * (b + first_b + current_b - 2 * selected_b) + fixed
            assert alternatives.isdisjoint({int(first_answer), int(second_answer)})
            factors[source_a, source_b, op_a, op_b] += 1
        assert len(factors) == 16 and set(factors.values()) == {1}


def test_recall_and_restated_change_only_the_same_slots_and_preserve_the_validation_panel(tmp_path):
    panels = []
    for arm in ("format", "recall", "restated", "review", "guided"):
        path = tmp_path / arm
        materialize.build_data(arm, False, str(path))
        panels.append(list(audit.read_tasks(path / "train.parquet").values()))
        if arm != "format":
            assert audit.read_tasks(path / "validation.parquet") == audit.read_tasks(
                tmp_path / "format/validation.parquet"
            )

    sources = Counter()
    replaced = Counter()
    for slot, (base, recall, restated, review, guided) in enumerate(zip(*panels, strict=True)):
        if recall == base:
            assert restated == review == guided == base
            continue
        assert recall.answer == restated.answer == review.answer == guided.answer
        assert recall.prompt == review.prompt[:-2] == guided.prompt[:-2]
        assert review.prompt[-2] == guided.prompt[-2]
        assert review.prompt[-2][0] == "assistant"
        assert review.prompt[-1][0] == guided.prompt[-1][0] == "user"
        assert review.prompt[-1] != guided.prompt[-1]
        assert recall.domain == restated.domain
        assert recall.task_id.rsplit("-", 1)[0] == restated.task_id.rsplit("-", 1)[0]
        assert recall.prompt[:-1] == restated.prompt[:-1]
        assert [r for r, _ in recall.prompt] == ["user", "assistant", "user", "assistant", "user"]
        final = recall.prompt[-1][1]
        assert restated.prompt[-1][1].endswith(final) and restated.prompt[-1][1] != final
        origins = tuple(re.findall(r"Start from the (most recent|initial) number", final))
        sources[slot // 128, recall.domain, origins] += 1
        role, _, syntax = base.task_id.rsplit("-", 1)[-1].partition("_")
        replaced[slot // 128, role, syntax] += 1
    assert sources == {
        (block, f"sequence_{story}", (left, right)): 1
        for block in range(32)
        for story in ("weaving", "pottery", "astronomy", "parcel_loading")
        for left in ("initial", "most recent")
        for right in ("initial", "most recent")
    }
    assert replaced == {
        (block, role, syntax): 1
        for block in range(32)
        for role in ("direct", "neutral", "revision", "conflict")
        for syntax in ("", "json", "field", "fenced")
    }
