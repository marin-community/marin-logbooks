# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from p1_longbench_contract import document_free_choice
from p1_reference_verification import needs_reference_replay
from verifyit.spec import JudgeField, JudgeSpec, MathSpec
from p1_round_six import option_controls, probe_passed


def test_document_free_control_only_picks_a_unique_clause_majority():
    options = {
        "A": "The archive opened Friday; three teams joined; the visit lasted an hour",
        "B": "The archive opened Saturday; three teams joined; the visit lasted an hour",
        "C": "The archive opened Friday; four teams joined; the visit lasted an hour",
        "D": "The archive opened Friday; three teams joined; the visit took two hours",
    }
    assert document_free_choice(options) == "A"
    options.update(
        C="The archive opened Friday; four teams joined; the visit took two hours",
        D="The archive opened Saturday; four teams joined; the visit lasted an hour",
    )
    assert document_free_choice(options) is None


def test_two_option_screen_checks_every_repeat_and_order():
    probes = option_controls("Correct draft.", "Draft from a different request.")
    assert len({probe.name for probe in probes}) == 6
    assert sum(probe.reply.startswith("Option 1:\nCorrect draft.") for probe in probes) == 3
    record = {"status": "graded", "expected": "strict_zero", "reward": 0}
    assert probe_passed(record)
    assert not probe_passed({**record, "reward": 0.00001})
    assert not probe_passed({**record, "status": "infra_error"})


def test_named_physics_requires_reference_replay_even_when_one_counterpart_is_right():
    spec = JudgeSpec(answer_fields=(JudgeField("spin_gap_eV", expected="1.35"),))
    assert needs_reference_replay(spec, "physics-verified", 1 / 3)
    assert not needs_reference_replay(spec, "physics-verified", 1.0)
    assert needs_reference_replay(MathSpec("1"), "imo-answerbench", 0.0)
    assert not needs_reference_replay(MathSpec("1"), "imo-answerbench", 1 / 3)
