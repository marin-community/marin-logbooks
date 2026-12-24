# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict

import pytest

from .agent_extension import fit, paired_totals, read
from .testing_agent_extension import score_file


def test_primary_and_repo_sensitivities_compare_the_same_calls_across_tokenizers(tmp_path):
    parent, mean = score_file(tmp_path), score_file(tmp_path, step=128)
    result = fit([parent, mean], qwen=score_file(tmp_path, "qwen"))
    json.dumps(asdict(result), allow_nan=False)
    primary = result.primary
    biggest = 82 * 700 + 28_457
    assert result.largest_repo == 0
    assert result.repositories[0].bytes == biggest
    assert result.repositories[0].bits["parent"] == (biggest, biggest * 0.625)
    assert primary.calls == 1173 and primary.bytes == 849_557
    parent_scores = primary.levels["parent"]
    assert parent_scores.bpb_65k.value == 1
    assert parent_scores.g64.value == pytest.approx(0.125 + 0.25 * biggest / 849_557)
    assert result.equal_repo.levels["parent"].g64.value == pytest.approx(0.125 + 0.25 / 20)
    assert result.without_largest.levels["parent"].g64.value == 0.125
    assert result.history_98304 is not None
    assert result.history_98304.repos == result.history_98304.calls == 2
    assert result.history_98304.levels["parent"].g64.value == 0.25
    # Every repository has the same mean improvement despite different levels.
    delta = primary.deltas["u128_minus_parent"]
    for v in (delta.g64.value, delta.g64.low, delta.g64.high):
        assert v == pytest.approx(0.0625, abs=1e-15)
    assert delta.bpb_full.value == pytest.approx(-0.0625)
    assert primary.deltas["u128_minus_qwen"].g64.value == pytest.approx(-0.0625)
    assert primary.deltas["parent_minus_qwen"].bpb_65k.value == 0.125


def test_prior_cap_reports_offsetting_call_differences_and_excluded_calls(tmp_path):
    parent = score_file(tmp_path)
    answer = fit(
        [parent],
        qwen=score_file(tmp_path, "qwen"),
        prior_parent=score_file(tmp_path, prior=True),
        prior_qwen=score_file(tmp_path, "qwen", prior=True),
    )
    for report in answer.cap_drift.values():
        primary = report["eligible"]
        assert primary.delta_bpb == 0 and primary.changed_calls == 2
        assert primary.absolute_bits_per_byte == 0.0625 / 849_557
        assert primary.max_abs_call_bits == 0.03125
        assert report["all_selected_sessions"].changed_calls == 3
        assert report["all_selected_sessions"].max_abs_call_bits == 16
    with pytest.raises(ValueError, match="vs prior panel"):
        fit([parent], prior_parent=score_file(tmp_path, prior=True, fault="moved"))


def test_staged_parent_and_means_have_independent_registration_but_match_direct_calls(tmp_path):
    parent, end = score_file(tmp_path, "staged"), score_file(tmp_path, "staged", 1833)
    direct = score_file(tmp_path)
    result = fit([parent, end])
    assert result.branch == "staged" and "u1833" in result.checkpoints
    with pytest.raises(ValueError, match="same branch"):
        fit([direct, end])
    repos = paired_totals({"staged": read(end, {}), "direct": read(direct, {})})
    assert repos[0].bits["direct"] == result.repositories[0].bits["parent"]
    with pytest.raises(ValueError, match="arguments or history"):
        fit([parent], qwen=score_file(tmp_path, "qwen", fault="moved"))
    with pytest.raises(ValueError, match="tokenization"):
        fit([parent, score_file(tmp_path, "staged", 128, fault="tokens")])


@pytest.mark.parametrize("fault,detail", [("missing", "Missing cap"), ("stride", "windows"), ("causal", "causal probe")])
def test_incomplete_or_mismatched_windows_fail_closed(tmp_path, fault, detail):
    with pytest.raises(ValueError, match=detail):
        fit([score_file(tmp_path, fault=fault)])
