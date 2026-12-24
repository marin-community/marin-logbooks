# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .mrcr import summarize
from .mrcr_effect import compare
from .testing_corpus import mrcr_scores


def _candidate(reference, name, transform):
    path = reference.with_name(name)
    rows = [json.loads(line) for line in reference.read_text().splitlines()]
    for row in rows:
        transform(row)
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    return path


def test_paired_changes_preserve_the_frozen_recovery_and_tokenizer_specific_perplexities(tmp_path):
    cases = [
        (2, 4096, 1, 5, 3, 1.5),
        (2, 4097, 3, 1, 1, 1.5),
        (4, 16384, 2, 2, 1, 1),
        (8, 32768, 2, 2, 1, 1),
    ]
    panel, base = mrcr_scores(tmp_path, cases)

    def improve(row):
        # Two thirds of the .75 gain comes from worsening the truncated condition.
        if row["condition"] == "4k":
            row["bits"] += 0.5 * row["n_bytes"]
        if row["condition"] in {"full", "remove_needle"}:
            row["bits"] -= 0.25 * row["n_bytes"]
        if row["condition"] == "remove_needle":
            index = int(row["uid"].split("-")[-1])
            row["bits"] += 0.125 * cases[index][4] * row["n_bytes"]

    better = _candidate(base, "better", improve)
    other = _candidate(base, "other", lambda row: row.update(n_tokens=2 * row["n_tokens"]))
    rows = {(r.group, r.model): r for r in compare(panel, base, [better, other])}
    for original in summarize(panel, [base, better, other]):
        group = f"needles={original.needles}" if original.needles else "overall"
        result = rows[group, original.model]
        assert result.recovery == original.recovery
        assert result.ppl_4k == original.ppl["4k"]
        assert result.ppl_full == original.ppl["full"]

    ref = rows["overall", str(base)]
    assert ref.recent_bpb.value == 4
    assert ref.full_bpb.value == ref.gain_bpb.value == 2
    assert ref.recovery is not None and ref.recovery.low < ref.recovery.high
    assert ref.delta_recent_bpb is ref.delta_full_bpb is ref.delta_gain_bpb is ref.delta_recovery is None
    candidate = rows["overall", str(better)]
    for change, expected in [
        (candidate.delta_recent_bpb, 0.5),
        (candidate.delta_full_bpb, -0.25),
        (candidate.delta_gain_bpb, 0.75),
        (candidate.delta_recovery, 0.125),
    ]:
        assert change is not None
        assert (change.value, change.low, change.high) == pytest.approx([expected] * 3)
    different = rows["overall", str(other)]
    assert different.ppl_full.value == 2
    assert different.ppl_4k.value == 4
    assert different.full_bpb == ref.full_bpb
    assert different.gain_bpb == ref.gain_bpb


def test_distance_bands_use_inclusive_generator_starts_and_extend_to_262k(tmp_path):
    distances = [4096, 16383, 16384, 32767, 32768, 65535, 65536, 131071, 131072]
    panel, base = mrcr_scores(tmp_path, [(2, d, 1, i + 1, 1, 1) for i, d in enumerate(distances)])
    rows = compare(panel, base, [])
    assert {r.group: (r.conversations, r.full_bpb.value) for r in rows if r.group.startswith("distance")} == {
        "distance=[4096,16384)": (2, 1.5),
        "distance=[16384,32768)": (2, 3.5),
        "distance=[32768,65536)": (2, 5.5),
        "distance=[65536,131072)": (2, 7.5),
        "distance=[131072,inf)": (1, 9),
    }


def test_recovery_change_needs_both_oracle_gates_even_if_point_ratios_are_finite(tmp_path):
    panel, weak = mrcr_scores(tmp_path, [(2, 8192, 1, 1, i % 2, 1) for i in range(8)])

    def clear_oracle(row):
        if row["condition"] == "oracle":
            row["bits"] = 5

    clear = _candidate(weak, "clear", clear_oracle)
    for reference, candidate in [(weak, clear), (clear, weak)]:
        rows = compare(panel, reference, [candidate])
        for row in rows:
            assert (row.recovery is None) == (row.model == str(weak))
            assert row.delta_recovery is None
        assert rows[1].delta_gain_bpb is not None


def test_comparisons_require_identical_control_prompts(tmp_path):
    panel, base = mrcr_scores(tmp_path, [(2, 8192, 2, 1, 1, 1)])

    def alter_oracle(row):
        if row["condition"] == "oracle":
            row["prompt_hash"] = "different"

    changed = _candidate(base, "changed", alter_oracle)
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        compare(panel, base, [changed])
