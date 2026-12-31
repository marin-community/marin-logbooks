# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import demonstrate, focus, workshop


def test_retraction_preserves_the_revised_spares_and_lead():
    # Initially 44 labels, 4 to a sheet, 7 spares. A later note changes spares to 4.
    keep = workshop.example(21, 2, False)
    apply = workshop.example(21, 2, True)
    assert keep.task.messages[:-1] == apply.task.messages[:-1]
    assert "Retract" in keep.task.messages[-1]["content"]
    assert keep.expected == "T-601 / moss / Jia / 44 / 15"
    assert apply.expected == "T-601 / moss / Jia / 56 / 18"


def test_counts_change_the_right_derived_quantity():
    bakery, printer, coach, arcade = workshop.ACTIVITIES
    assert bakery.compute(23, 7, 5) == 166
    assert printer.compute(23, 7, 5) == 9
    assert coach.compute(23, 7, 5) == 271
    assert arcade.compute(23, 7, 5) == 21


def test_one_sided_success_does_not_enter_the_training_set():
    cases = workshop.panel(21, 2)
    rows = {
        c.task.id: dict(answer=c.expected, reasoning_content="Check.", flags={}, finish_reason="stop") for c in cases
    }
    rows["workshop/21/0/0"]["finish_reason"] = "length"
    pairs = demonstrate.matched(cases, rows)
    assert len(pairs) == 1
    assert {c.task.id for c in pairs[0]} == {"workshop/21/1/0", "workshop/21/1/1"}
    rows["workshop/21/1/1"]["answer"] = rows["workshop/21/1/0"]["answer"]
    assert not demonstrate.matched(cases, rows)


def test_teacher_prompt_uses_no_answer_and_export_keeps_original_policy(tmp_path):
    cases = [workshop.example(focus.SEED, i, edit) for i in range(len(workshop.Rule)) for edit in (False, True)]
    rows = {
        c.task.id: dict(answer=c.expected, reasoning_content="Complete.", flags={}, finish_reason="stop") for c in cases
    }
    assert focus.teacher(cases[0]).messages[0]["content"].endswith(focus.GUIDANCE)
    assert focus.teacher(cases[0]).messages[1:] == cases[0].task.messages[1:]
    out = tmp_path / "train.jsonl"
    demonstrate.export(demonstrate.matched(cases, rows), rows, out, 1)
    assert focus.GUIDANCE not in out.read_text()
    assert len(out.read_text().splitlines()) == 12
