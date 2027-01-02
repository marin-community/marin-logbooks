# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from . import hardmix, hardmix_format, hardmix_monitor, release_worked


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


def test_binary_alternatives_use_the_question_key_and_cover_every_distractor():
    for answer in "ABCD":
        items = [hardmix_format.pair("Question", answer, i) for i in range(16, 32)]
        assert sum(item.label == "yes" for item in items) == 8
        negatives = set()
        for item in items:
            query = item.stem.split()[-2]
            assert (query == answer) == (item.label == "yes")
            if item.label == "no":
                negatives.add(query)
        assert negatives == set("ABCD") - {answer}


def test_control_keeps_math_slots_and_direct_question_content_paired():
    math = [{"math": i} for i in range(6)]
    training = [hardmix_format.pair("Stem", "C", i) for i in (0, 17)]
    arms = hardmix_format.mixes(math, training)
    direct = {}
    for left, right in zip(arms["sentence"], arms["literal"], strict=True):
        if "math" in left:
            assert left == right
            continue
        assert left["messages"][0]["content"].rsplit("\n", 1)[0] == right["messages"][0]["content"].rsplit("\n", 1)[0]
        direct[right["messages"][1]["content"]] = left["messages"][1]["content"]
    assert direct == {"C": "Option C is correct.", "no": "No, option D is incorrect."}


def test_monitor_sends_no_targets_and_preserves_mode():
    rows = [
        {"subject": "number_theory", "question": "Compute.", "target": "private", "level": "hidden"},
        {"subject": "gsm", "question": "How many?", "target": "sensitive"},
    ]
    packet = hardmix_monitor.packet(rows)
    math, direct = packet["options"]
    assert math["chat_template_kwargs"]["enable_thinking"]
    assert not direct["chat_template_kwargs"]["enable_thinking"]
    assert direct["messages"] == [{"role": "user", "content": "How many?"}]
    assert all(s not in str(packet) for s in ("private", "sensitive", "hidden"))
