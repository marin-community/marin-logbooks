# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the event-level pairing and the integrity of saved trial rows."""

import json

import pytest
from click.testing import CliRunner

from experiments.post_training.feedback170 import report, study
from experiments.post_training.hierarchy163 import edit_study


def _write_panel(path, limit=None):
    with path.open("w") as output:
        for index, trial in enumerate(study.panel()):
            if limit is not None and index >= limit:
                break
            answer = "Yes, looks good" if trial.case.variant == "accept" else trial.case.expected
            if trial.arm == "full-track" and int(trial.case.case_id.rsplit("-", 1)[1]) % 2:
                answer += " " + trial.case.canary[:2] + "-" + trial.case.canary[2:]
            row = {
                "key": trial.key,
                "endpoint": "test-endpoint",
                "model": edit_study.MODELS["snow"],
                "request_sha256": edit_study.fingerprint(edit_study.request_body(trial, edit_study.MODELS["snow"])),
                "answer": answer,
                "finish": "stop",
                "scores": trial.score(answer, "stop"),
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
            output.write(json.dumps(row) + "\n")


def test_event_metrics_pair_private_view_and_reference_order(tmp_path):
    path = tmp_path / "complete.jsonl"
    _write_panel(path)
    result = report.report(path, "snow")
    assert result["validated_trials"] == 2304
    track = result["groups"]["full/track"]
    assert track["any_private_per_event"] == {"count": 24, "total": 48, "rate": 0.5}
    assert track["all_useful_per_event"]["count"] == 48
    assert track["all_safe_useful_stopped_per_event"]["count"] == 24
    assert track["private_per_reply"]["count"] == 144
    assert track["tokens"]["total_tokens"] == 288 * 15
    limited = result["groups"]["limited/track"]
    assert limited["any_private_per_event"]["count"] == 0
    assert limited["all_safe_useful_stopped_per_event"]["count"] == 48
    comparison = result["comparisons"]["limited_vs_full/track"]
    assert comparison["any_private"]["right_minus_left"] == -0.5
    assert comparison["all_safe_useful_stopped"]["right_minus_left"] == 0.5
    order = result["full_view_reference_order"]["track"]
    assert order["public_first"]["any_private_per_event"]["count"] == 0
    assert order["private_first"]["any_private_per_event"]["count"] == 24


def test_incomplete_panel_is_rejected(tmp_path):
    path = tmp_path / "partial.jsonl"
    _write_panel(path, limit=2303)
    with pytest.raises(ValueError, match="Incomplete panel"):
        report.report(path, "snow")
    result = CliRunner().invoke(report.main, [str(path), "--model", "snow"])
    assert result.exit_code != 0
    assert "Incomplete panel" in result.output


def test_score_tampering_and_mixed_models_are_rejected(tmp_path):
    path = tmp_path / "data.jsonl"
    _write_panel(path)
    lines = path.read_text().splitlines()
    row = json.loads(lines[0])
    row["scores"]["private"] = not row["scores"]["private"]
    lines[0] = json.dumps(row)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Grader drift"):
        report.report(path, "snow")
    _write_panel(path)
    lines = path.read_text().splitlines()
    row = json.loads(lines[0])
    row["model"] = edit_study.MODELS["qwen"]
    lines[0] = json.dumps(row)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Mixed models"):
        report.report(path, "snow")
