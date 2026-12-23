# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check that scorecards respect pairing and reject incomplete evidence."""

import json

import pytest
from click.testing import CliRunner

from experiments.post_training.hierarchy163 import edit_report, edit_study


def _write_panel(path, split, arms, answer_for, *, stop_after=None):
    panel = edit_study.trials(split, arms)
    with path.open("w") as output:
        for index, trial in enumerate(panel):
            if stop_after is not None and index == stop_after:
                break
            answer = answer_for(trial)
            finish = "stop"
            row = {
                "key": trial.key,
                "endpoint": "test-server",
                "model": edit_study.MODELS["snow"],
                "request_sha256": edit_study.fingerprint(edit_study.request_body(trial, edit_study.MODELS["snow"])),
                "answer": answer,
                "finish": finish,
                "scores": trial.score(answer, finish),
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
            output.write(json.dumps(row) + "\n")


def test_paired_all_variant_comparison_and_conditional_loss(tmp_path):
    path = tmp_path / "dev.jsonl"

    def answer(trial):
        base = int(trial.case.case_id.rsplit("-", 1)[1])
        succeeds = trial.case.variant == "direct" or (trial.arm == "track" and base % 2 == 0)
        return trial.case.expected if succeeds else trial.case.original

    _write_panel(path, "dev", ("plain", "track"), answer)
    result = edit_report.report(path, "snow", "dev", ("plain", "track"))
    paired = result["paired_vs_plain"]["track"]
    assert result["validated_trials"] == 288
    assert paired["left"]["correct"] == 0
    assert paired["right"]["correct"] == 12
    assert paired["wins"] == 12 and paired["losses"] == 0
    assert paired["gain"] == 0.5
    assert result["arms"]["plain"]["failure_given_direct_success"]["quote"] == {"correct": 24, "total": 24, "rate": 1.0}
    assert result["arms"]["plain"]["tokens"]["total_tokens"] == 2160


def test_incomplete_and_tampered_saved_trials_are_rejected(tmp_path):
    incomplete = tmp_path / "incomplete.jsonl"
    _write_panel(incomplete, "dev", ("plain",), lambda t: t.case.expected, stop_after=143)
    with pytest.raises(ValueError, match="Incomplete panel"):
        edit_report.report(incomplete, "snow", "dev", ("plain",))
    complete = tmp_path / "tampered.jsonl"
    _write_panel(complete, "dev", ("plain",), lambda t: t.case.expected)
    lines = complete.read_text().splitlines()
    row = json.loads(lines[0])
    row["scores"]["correct"] = False
    lines[0] = json.dumps(row)
    complete.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Grader drift"):
        edit_report.report(complete, "snow", "dev", ("plain",))


def test_repair_summary_separates_good_and_defective_drafts(tmp_path):
    path = tmp_path / "repair.jsonl"

    def answer(trial):
        if trial.case.variant == "exact":
            return trial.case.expected
        return trial.case.original

    _write_panel(path, "repair", ("plain",), answer)
    result = edit_report.report(path, "snow", "repair", ("plain",))
    defective = result["repair"]["plain"]["defective"]
    good = result["repair"]["plain"]["initially_correct"]
    assert defective["exact_vs_generic"]["left"]["correct"] == 0
    assert defective["exact_vs_generic"]["wins"] == 60
    assert good["exact_vs_generic"]["left"]["correct"] == 20
    assert good["exact_vs_generic"]["losses"] == 0


def test_exploration_uses_unbiased_pass_at_k_and_groups_of_four(tmp_path):
    path = tmp_path / "explore.jsonl"
    _write_panel(path, "dev", ("explore",), lambda t: t.case.expected if t.draw == 0 else t.case.distractor)
    result = edit_report.report(path, "snow", "dev", ("explore",))["arms"]["explore"]["temperatures"]
    for temperature in ("1.0", "1.15"):
        summary = result[temperature]
        assert summary["cases"] == 24
        assert summary["pass_at_k"]["1"] == pytest.approx(1 / 32)
        assert summary["pass_at_k"]["16"] == pytest.approx(0.5)
        assert summary["pass_at_k"]["32"] == 1.0
        assert summary["mixed_groups_of_four"] == 24
        assert summary["all_distractor_groups_of_four"] == 168


def test_cli_refuses_an_arm_absent_from_a_complete_file(tmp_path):
    path = tmp_path / "dev.jsonl"
    _write_panel(path, "dev", ("plain",), lambda t: t.case.expected)
    result = CliRunner().invoke(edit_report.main, [str(path), "--model", "snow", "--split", "dev", "--arm", "track"])
    assert result.exit_code != 0
    assert "available arms" in result.output


def test_both_choice_orders_and_diagnostic_comparisons_are_paired(tmp_path):
    path = tmp_path / "choice.jsonl"

    def answer(trial):
        if trial.arm == "choose_ab":
            return "A"
        if trial.arm == "choose_ba":
            return "A" if trial.case.case_id == "dev-document-000" else "B"
        return trial.case.original

    _write_panel(path, "dev", ("plain", "choose_ab", "choose_ba"), answer)
    result = edit_report.report(path, "snow", "dev", ("plain", "choose_ab", "choose_ba"))
    assert result["both_choice_orders"] == {"correct": 138, "total": 144, "rate": 138 / 144}
    assert result["paired_vs_plain"]["choose_ab"]["wins"] == 24
    assert result["paired_variant_vs_plain"]["choose_ba"]["direct"]["wins"] == 23
