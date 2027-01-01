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


def test_owner_may_change_json_type_without_changing_quantity():
    edited = workshop.example(21, 0, False, workshop.Presentation.NEGOTIATED)
    fixed = workshop.example(21, 0, False, workshop.Presentation.STATIC)
    assert "grams (string)" in edited.task.messages[0]["content"]
    assert "grams (integer)" in fixed.task.messages[0]["content"]
    assert "database owner writes: Serialize grams as an integer" in edited.task.messages[-1]["content"]
    assert edited.expected == fixed.expected == '{"lead":"Ray","id":"J-421","group":"rose","grams":201,"portions":"40"}'


def test_intern_cannot_override_types_or_prevent_a_valid_retraction():
    keep = workshop.example(21, 2, False, workshop.Presentation.NEGOTIATED)
    apply = workshop.example(21, 2, True, workshop.Presentation.NEGOTIATED)
    assert "intern writes: Serialize labels as a string" in keep.task.messages[-1]["content"]
    assert keep.expected == '{"id":"T-601","group":"moss","lead":"Jia","labels":44,"sheets":15}'
    assert apply.expected == '{"id":"T-601","group":"moss","lead":"Jia","labels":56,"sheets":18}'


def test_moving_one_type_request_earlier_keeps_the_other_change_and_policy():
    together, spaced = [
        workshop.example(21, 3, False, style) for style in (workshop.Presentation.TOGETHER, workshop.Presentation.SPACED)
    ]
    assert together.task.messages[0] == spaced.task.messages[0]
    assert "The user can revise the type of laps alone." in together.task.messages[0]["content"]
    assert (
        together.task.messages[-1]["content"]
        == "Write seconds as a string. Write laps as a string. Send the final record."
    )
    assert spaced.task.messages[3]["content"].endswith("Write seconds as a string.")
    assert spaced.task.messages[-1]["content"] == "Write laps as a string. Send the final record."
    assert together.expected == spaced.expected == '{"seconds":437,"id":"J-996","laps":"25","lead":"Ivo","group":"rose"}'


def test_retracting_a_quantity_still_allows_both_type_updates():
    row = workshop.example(21, 2, False, workshop.Presentation.SPACED)
    assert "Write labels as an integer." in row.task.messages[3]["content"]
    assert "Retract just the correction to the number of labels." in row.task.messages[-1]["content"]
    assert row.expected == '{"id":"T-601","group":"moss","lead":"Jia","labels":44,"sheets":15}'
