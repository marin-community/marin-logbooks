# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .corpus import TOKENIZER_REVISION, Example
from .long_agents import write_panel
from .policy_comparison import compare
from .test_conditional_ensemble import CORRECTED, NATIVE, _mixture, _row

SHIFT = {"4k": 0.03, "16k": 0.02, "32k": 0.01, "full": -0.01}


def _panel(root, *sources):
    prompts = {cap: cap for cap in SHIFT}
    examples = [
        Example("book", "a", prompts, "cat"),
        Example("book", "b", prompts, "échoes"),
        Example("code", "a", prompts, "x" * 20),
        Example("agent", "a", prompts, "y" * 8),
    ]
    examples = [ex for ex in examples if ex.source in sources]
    prefix = "-".join(sources)
    corpus = root / f"{prefix}.gz"
    digest = write_panel(corpus, examples)

    def scores(recipe):
        rows = []
        for ex in examples:
            for cap in prompts:
                row = _row(ex, cap)
                row["conditional"]["temperature"] = 16
                row.update(
                    checkpoint=recipe,
                    dataset_hash=digest,
                    stage="ctx65k",
                    size="d2048",
                    tokenizer_revision=TOKENIZER_REVISION,
                )
                if recipe == "joint":
                    change = row["n_bytes"] * SHIFT[cap]
                    row["token_bits"][0] += change
                    row["bits"] += change
                    row["first_bits"] += change
                rows.append(json.dumps(row) + "\n")
        path = root / f"{prefix}-{recipe}.jsonl"
        path.write_text("".join(rows if recipe == "standard" else reversed(rows)))
        return path

    return corpus, scores("standard"), scores("joint")


def test_joint_offsets_stay_paired_across_caps_policies_and_split_panels(tmp_path):
    single = _panel(tmp_path, "book", "code")
    split = [_panel(tmp_path, "book", "agent"), _panel(tmp_path, "code")]
    rows = {(r.source, r.candidate, r.reference): r for r in compare(split, 0.125)}
    for r in compare([single], 0.125):
        assert r == rows[r.source, r.candidate, r.reference]
    assert rows["agent", "standard_native", None].bpb_full.value == pytest.approx(6 / 8)
    native = rows["book_code", "standard_native", None]
    # The two books contribute 10 UTF-8 bytes, the single code example 20.
    assert native.bpb_full.value == pytest.approx((12 / 10 + 6 / 20) / 2)
    assert native.bpb_full.low < native.bpb_full.high
    for method in ("native", "bias"):
        delta = rows["book_code", "joint_" + method, "standard_" + method]
        for x, expected in zip(
            (delta.bpb_4k, delta.bpb_16k, delta.bpb_32k, delta.bpb_full, delta.g4, delta.g16),
            (*SHIFT.values(), 0.04, 0.03),
            strict=True,
        ):
            assert (x.value, x.low, x.high) == pytest.approx([expected] * 3)
    # The weaker bias saves 0.01 BPB on both views for each recipe.
    assert rows["book", "joint_both", "joint_native"].bpb_4k.value == pytest.approx(-0.01)
    assert rows["book", "joint_both", "standard_native"].bpb_4k.value == pytest.approx(0.02)
    paired = rows["book", "joint_both", "standard_both"]
    assert paired.bpb_full.value == pytest.approx(rows["book", "joint_ensemble", "standard_ensemble"].bpb_full.value)


def test_stronger_bias_uses_its_own_short_view_per_cap(tmp_path):
    panel = _panel(tmp_path, "code")
    results = {(r.candidate, r.reference): r for r in compare([panel], 0.25)}
    row = results["joint_both", "joint_native"]

    def mixed(cap):
        def adjusted(view):
            first, *rest = CORRECTED[view]
            return [first + SHIFT[view] * 20, *rest]

        return _mixture(adjusted("4k"), adjusted(cap)) / 20

    assert row.bpb_full.value == pytest.approx(mixed("full") - (sum(NATIVE["full"]) / 20 + SHIFT["full"]))
    assert results["joint_both", None].g16.value == pytest.approx(mixed("16k") - mixed("full"))
    assert results["joint_both", "standard_native"].bpb_32k.value == pytest.approx(
        mixed("32k") - sum(NATIVE["32k"]) / 20
    )


@pytest.mark.parametrize("field", ["tokenizer_revision", "size", "prompt_hash", "checkpoint", "temperature"])
def test_rejects_unmatched_settings_or_inputs_across_panels(tmp_path, field):
    book, code = _panel(tmp_path, "book"), _panel(tmp_path, "code")
    path = code[2]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if field == "temperature":
        rows[-1]["conditional"][field] = 32
    elif field in {"prompt_hash", "tokenizer_revision"}:
        rows[-1][field] = "other"
    else:
        for row in rows:
            row[field] = "other"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=r"tokenizer|Different"):
        compare([book, code], 0.25)


def test_repeated_domain_cannot_overwrite_a_previous_panel(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        compare([_panel(tmp_path, "book", "agent"), _panel(tmp_path, "book", "code")], 0.125)
