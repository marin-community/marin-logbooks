# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from . import hardmix, release_worked


def test_reserved_variants_cannot_enter_the_monitor_or_training():
    rows = [{"question": f"Case {chr(65+i//26)}{chr(65+i%26)}", "answer": "Some work #### 12"} for i in range(225)]
    rows.append({"question": "  COST  83  ", "answer": "More work #### 9"})
    blocked = {release_worked.pattern("Cost 42")}
    held, pool = hardmix.split_pool(rows, "gsm", blocked)["gsm"]
    assert len(held) == 64
    assert len(pool) == 161
    assert all("COST" not in r.question for r in held + pool)
    assert not {r.question for r in held}.intersection(r.question for r in pool)
    assert hardmix.split_pool(rows[::-1], "gsm", blocked)["gsm"] == (held, pool)


def test_monitor_does_not_screen_for_short_replies():
    rows = [{"question": f"Case {chr(65+i//26)}{chr(65+i%26)}", "answer": "Work #### 1"} for i in range(225)]
    held, _ = hardmix.split_pool(rows, "gsm", set())["gsm"]
    example = next(row for row in rows if row["question"] == held[0].question)
    example["answer"] = "work " * 4096 + "#### 1"
    updated, _ = hardmix.split_pool(rows, "gsm", set())["gsm"]
    assert updated[0].question == held[0].question
    assert len(updated[0].derivation) > 4096
