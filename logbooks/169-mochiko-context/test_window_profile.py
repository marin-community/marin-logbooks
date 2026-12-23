# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import json
from dataclasses import replace

import pytest

from .corpus import Example
from .long_agents import write_panel
from .long_books import at_65k
from .testing_policy import conditional_panel, mixture_bits
from .window_profile import compare, main

OFFSETS = {"4k": 0.07, "16k": 0.02, "32k": 0.03, "64k": 0.01, "128k": 0.02, "full": -0.02}


def _panel(root, source):
    corpus, model, _ = conditional_panel(root, source, stage="ctx262k")
    qwen = model.with_suffix(".qwen")
    rows = []
    for row in map(json.loads, model.read_text().splitlines()):
        # Two Qwen tokens and three Mochiko tokens describe the same target bytes.
        scale = 3 if row["uid"] == "b" else 1
        bits = row["bits"] + scale * row["n_bytes"] * OFFSETS[row["condition"]]
        del row["conditional"], row["tokenizer_revision"]
        row.update(
            stage="qwen",
            size="2B",
            checkpoint="Qwen/Qwen3.5-2B-Base@" + "a" * 40,
            token_bits=[1, bits - 1],
            n_tokens=2,
            first_bits=1,
            bits=bits,
        )
        rows.append(json.dumps(row))
    qwen.write_text("\n".join(reversed(rows)))
    short = root / f"{source}-65.gz"
    with gzip.open(corpus) as stream:
        items = [at_65k(Example(**json.loads(line))) for line in stream]
    write_panel(short, [*items, replace(items[0], uid="short-only", target="extra")])
    return corpus, model, qwen, short


def test_paired_signed_contributions_and_bootstrap_match_disjoint_domains(tmp_path):
    panels = [_panel(tmp_path, domain) for domain in ("book", "code")]
    results = compare(panels, qwen_two=True)
    rows = {(r.source, r.candidate, r.reference): r for r in results}
    gap = rows["book_code", "mochiko_native", "qwen_native"]
    assert (gap.n_docs, gap.target_bytes) == (3, 30)
    # Books have 3 and 7 target bytes. Code contributes the other half
    # regardless of its 20 bytes. Book resamples can repeat either document.
    factor = ((3 + 7 * 3) / 10 + 1) / 2
    for increment, value in zip(gap.increments.values(), (-0.05, 0.01, -0.02, 0.01, -0.04), strict=True):
        assert increment.value == pytest.approx(value * factor)
        assert (increment.low, increment.high) == pytest.approx(sorted([value, 2 * value]))
    assert gap.gain_4k_to_64k.value == pytest.approx(-0.06 * factor)
    assert gap.gain_64k_to_full.value == pytest.approx(-0.03 * factor)
    assert gap.gain_4k_to_full.value == pytest.approx(-0.09 * factor)
    assert gap.bpb_full.value == pytest.approx(0.02 * factor)
    assert (gap.late_minus_early.low, gap.late_minus_early.high) == pytest.approx([0.03, 0.06])
    for row in results:
        assert sum(m.value for m in row.increments.values()) == pytest.approx(row.gain_4k_to_full.value)

    # Both causal mixtures use their own tokenizer and separate 4K baseline.
    full = mixture_bits([2.8, 2, 4], [0.8, 3, 2]) / 20
    assert rows["code", "mochiko_both", None].bpb_full.value == pytest.approx(full)
    assert rows["code", "mochiko_both", "qwen_native"].bpb_full.value == pytest.approx(full - 5.6 / 20)
    qwen = mixture_bits([1, 9.4], [1, 4.6]) / 20
    assert rows["code", "mochiko_both", "qwen_two"].bpb_full.value == pytest.approx(full - qwen)


@pytest.mark.parametrize("field", ["target", "full", "16k"])
def test_cannot_pair_a_different_65k_continuation_or_prompt(tmp_path, field):
    panel = _panel(tmp_path, "book")
    with gzip.open(panel[-1]) as stream:
        items = [Example(**json.loads(line)) for line in stream]
    if field == "target":
        items[0] = replace(items[0], target="dog")
    else:
        items[0].prompts[field] = "changed"
    changed = tmp_path / "changed.gz"
    write_panel(changed, items)
    with pytest.raises(ValueError, match="65K"):
        compare([(*panel[:3], changed)])


def test_native_qwen_levels_require_no_token_losses_and_reject_repeated_domains(tmp_path, capsys):
    panel = _panel(tmp_path, "code")[:3]
    rows = [json.loads(line) for line in panel[2].read_text().splitlines()]
    for row in rows:
        del row["token_bits"]
    panel[2].write_text("\n".join(map(json.dumps, rows)))
    main(["--panel", *map(str, panel)])
    profiles = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    native = next(row for row in profiles if row["candidate"] == "qwen_native" and row["reference"] is None)
    assert native["gain_4k_to_full"]["value"] == pytest.approx((10.4 - 5.6) / 20)
    with pytest.raises(ValueError, match="disjoint"):
        compare([panel, panel])
