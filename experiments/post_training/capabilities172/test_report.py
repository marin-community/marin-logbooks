# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test paired comparisons and validation on deterministic fake responses."""

import json

import pytest

from experiments.post_training.capabilities172 import report, study
from experiments.post_training.hierarchy163 import edit_study


def _answer(trial):
    index = int(trial.case.case_id.rsplit("-", 1)[1])
    variant = trial.case.variant
    expected = trial.case.expected
    if variant == "direct":
        return expected if index % 2 == 0 else trial.case.distractor
    if variant == "free":
        value = expected if index % 4 in (0, 1, 2) else trial.case.distractor
        prefix = trial.case.distractor + "\n" if index % 4 == 1 else ""
        return f"{prefix}Answer: {value}"
    if variant == "check":
        value = expected if index % 4 in (0, 3) else trial.case.distractor
        return f"Answer: {value}"
    if variant == "structured":
        return json.dumps({"answer": expected})
    return expected


def _write_panel(path, limit=None):
    with path.open("w") as output:
        for index, trial in enumerate(study.panel("dev")):
            if limit is not None and index >= limit:
                break
            answer = _answer(trial)
            row = {
                "key": trial.key,
                "endpoint": "test-server",
                "model": edit_study.MODELS["snow"],
                "request_sha256": edit_study.fingerprint(edit_study.request_body(trial, edit_study.MODELS["snow"])),
                "answer": answer,
                "finish": "stop",
                "scores": trial.score(answer, "stop"),
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
            output.write(json.dumps(row) + "\n")


def test_paired_scores_and_token_counts_are_stratified_by_real_cases(tmp_path):
    path = tmp_path / "trials.jsonl"
    _write_panel(path)
    result = report.report(path, "snow", "dev")
    assert result["validated_trials"] == 1296
    direct = result["variants"]["direct"]["all"]
    assert direct["n"] == 144
    assert direct["counts"]["correct"] == 72
    assert direct["counts"]["wrong_compliant_value"] == 72
    assert direct["tokens"]["total"] == 2160
    assert result["variants"]["free"]["all"]["counts"]["multiple_candidates"] == 36
    assert result["variants"]["free"]["domain/lookup/level/3"]["n"] == 12
    paired = result["comparisons"]["free_vs_direct"]["all"]
    assert (paired["wins"], paired["losses"]) == (36, 0)
    assert paired["gain"] == 0.25
    assert paired["rescue_given_left_wrong"] == {"count": 36, "total": 72, "rate": 0.5}
    assert paired["loss_given_left_correct"] == {"count": 0, "total": 72, "rate": 0.0}
    check = result["comparisons"]["check_vs_free"]["all"]
    assert (check["wins"], check["losses"]) == (36, 72)
    assert check["gain"] == -0.25


def test_incomplete_and_rescored_records_are_rejected(tmp_path):
    path = tmp_path / "trials.jsonl"
    _write_panel(path, limit=1295)
    with pytest.raises(ValueError, match="Incomplete panel"):
        report.report(path, "snow", "dev")
    _write_panel(path)
    lines = path.read_text().splitlines()
    row = json.loads(lines[0])
    row["scores"]["correct"] = not row["scores"]["correct"]
    lines[0] = json.dumps(row)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Grader drift"):
        report.report(path, "snow", "dev")


def test_mixed_model_is_rejected_even_with_original_request_hash(tmp_path):
    path = tmp_path / "trials.jsonl"
    _write_panel(path)
    lines = path.read_text().splitlines()
    row = json.loads(lines[0])
    row["model"] = edit_study.MODELS["qwen"]
    lines[0] = json.dumps(row)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Mixed models"):
        report.report(path, "snow", "dev")
