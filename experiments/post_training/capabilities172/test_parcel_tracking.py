# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re

import pytest

from experiments.post_training.capabilities172 import parcel_tracking as parcels


def _read_backwards(start, moves):
    result = []
    for bin_number in range(1, 8):
        origin = bin_number
        for x, y in reversed(moves):
            if origin in (x, y):
                origin = y if origin == x else x
        result.append(start[origin - 1])
    return "".join(result)


def test_rendered_swaps_and_single_questions_recover_every_parcel():
    logs = set()
    for example in parcels.inventories():
        full, half, final, *parts = [t.messages[0]["content"] for t in example.tasks()]
        start = full.split("at the start: ")[1].splitlines()[0].split()
        moves = [(int(a), int(b)) for a, b in re.findall(r"Swap bins (\d+) and (\d+)\.", full)]
        assert len(moves) in {6, 14, 26}
        assert tuple(moves) not in logs
        logs.add(tuple(moves))
        assert _read_backwards(start, moves) == example.answer
        assert len(parts) == 7
        prefix = full.split("After all moves")[0]
        for n, text in enumerate(parts, 1):
            assert text.startswith(prefix)
            assert f"which parcel occupies bin {n}?" in text
            assert "Verified contents" not in text
        assert "Verified contents" not in full
        for text, end in [(half, len(moves) // 2), (final, len(moves))]:
            state = _read_backwards(start, moves[:end])
            assert f"after move {end}: {' '.join(state)}\n" in text
            assert text.startswith(prefix)
            assert text.split("After all moves")[1] == full.split("After all moves")[1]
    assert len(logs) == 84


def test_one_cutoff_breaks_assembly_and_one_separator_breaks_exact_inventory():
    items = parcels.inventories()[:3]
    rows = {}
    for index, ex in enumerate(items):
        for task in ex.tasks():
            view = task.id.split("/")[-1]
            answer = ex.answer
            finish = "stop"
            if view.startswith("bin-"):
                answer = ex.answer[int(view[-1]) - 1]
                if view == "bin-2" and index == 0:
                    finish = "length"
            if view == "whole" and index == 1:
                answer = ", ".join(ex.answer)
            if view == "whole" and index == 2:
                answer = ex.middle
            rows[task.id] = {
                "answer": answer,
                "finish_reason": finish,
                "flags": {},
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            }
    report = parcels.summarize(items, rows)
    assert report["scores"]["assembled"]["response_tokens"] == 84
    assert report["change"]["assembled"]["wins"] == 2
    assert report["change"]["assembled"]["losses"] == 1
    assert report["diagnostics"]["whole/6"]["normalized"] == 2
    assert report["diagnostics"]["whole/6"]["middle"] == 1
    assert report["scores"]["assembled"]["finish"]["incomplete"] == 1
    del rows[items[-1].key + "/bin-3"]
    with pytest.raises(ValueError, match="incomplete"):
        parcels.summarize(items, rows)
