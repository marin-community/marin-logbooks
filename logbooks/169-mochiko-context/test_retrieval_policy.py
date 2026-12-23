# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import numpy as np
import pytest

from .conditional_bias import _conditional_record
from .conditional_report import ARMS
from .corpus import TOKENIZER_REVISION, Example
from .long_agents import write_panel
from .measure import Trial, _record
from .retrieval_policy import compare

NATIVE = {"4k": [2, 4, 3], "16k": [2, 3, 2], "full": [1, 2, 3]}
CORRECTED = {"4k": [1, 3, 4], "16k": [3, 2, 1], "full": [1, 3, 1]}
EXPERTS = {"bm25": [1, 1, 1], "random": [4, 4, 5], "contiguous": [2, 3, 4]}


def _save(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))


def _panel(tmp_path, source, *, middle=True, checkpoint="tiny"):
    prompts = {"4k": "tail", "16k": "middle tail", "full": "root middle tail"}
    targets = ["abc", "ééé"] if source == "book" else ["a" * 12]
    examples = [Example(source, str(i), prompts, target) for i, target in enumerate(targets)]
    if source == "book":
        examples.append(Example("agent", "0", prompts, "agent-only"))
    corpus = tmp_path / f"{source}.gz"
    digest = write_panel(corpus, examples)
    meta = dict(
        checkpoint=checkpoint, size="d768", stage="ctx65k", tokenizer_revision=TOKENIZER_REVISION, dataset_hash=digest
    )
    conditional, retrieval = [], []
    for ex in examples:
        controls = {}
        for cap, width in (("4k", 3840), ("16k", 15_872), ("full", 64_256)):
            if cap == "16k" and not middle:
                continue
            trial = Trial(ex, cap, [1] * width, [2, 3, 4])
            logps = -math.log(2) * np.array(NATIVE[cap])
            delta = np.zeros((3, len(ARMS)))
            delta[:, tuple(ARMS).index("blend_0125")] = np.subtract(CORRECTED[cap], NATIVE[cap])
            row = _conditional_record(trial, logps, delta, guard=0, temperature=16, token_losses=True)
            conditional.append({**row, **meta})
            if cap != "16k":
                controls[cap] = {**_record(trial, logps, None, True), **meta}
        if ex.source == "agent":
            continue
        retrieval.extend(controls.values())
        for name, bits in EXPERTS.items():
            trial = Trial(Example(source, ex.uid, {name: name}, ex.target), name, [1] * 7936, [2, 3, 4])
            row = _record(trial, -math.log(2) * np.array(bits), None, True)
            start = {"bm25": 0, "random": 10, "contiguous": 110}[name]
            row["retrieval"] = dict(
                block_tokens=512,
                query_tokens=256,
                prefix_tokens=118 * 512,
                starts=[i * 512 for i in range(start, start + 8)],
                short_hash=controls["4k"]["prompt_hash"],
                full_hash=controls["full"]["prompt_hash"],
            )
            retrieval.append({**row, **meta})
    a, b = tmp_path / f"conditional-{source}", tmp_path / f"retrieval-{source}"
    _save(a, conditional)
    _save(b, retrieval)
    return a, b, corpus


def _oracle(control, cap, expert=None, mass=0):
    prior = np.array([(1 - mass) / 3, 2 * (1 - mass) / 3, mass])
    evidence = np.ones(3)
    total = 0.0
    for values in zip(control["4k"], control[cap], EXPERTS.get(expert, [0, 0, 0]), strict=True):
        weights = prior * evidence
        probabilities = np.exp2(-np.array(values))
        total -= np.log2((weights @ probabilities) / weights.sum())
        evidence = evidence**0.9375 * probabilities**0.25
    return total


def test_corrected_controls_and_frozen_priors_match_a_probability_oracle_across_disjoint_panels(tmp_path):
    panels = [_panel(tmp_path, "book"), _panel(tmp_path, "code")]
    results = compare(panels, 0.125)
    assert {r.source for r in results} == {"book", "code", "book_code"}
    # Two book targets contribute nine bytes and one code target contributes twelve.
    factor = (2 / 9 + 1 / 12) / 2
    pair = _oracle(CORRECTED, "full") * factor
    middle = _oracle(CORRECTED, "16k") * factor
    combined = {(r.mass, r.expert): r for r in results if r.source == "book_code"}
    for mass in (0.125, 0.25, 0.5, 0.75):
        for name in EXPERTS:
            row = combined[mass, name]
            full = _oracle(CORRECTED, "full", name, mass) * factor
            assert row.n_docs == 3
            assert row.two_view.value == pytest.approx(pair)
            assert row.full.value == pytest.approx(full)
            assert row.g4.value == pytest.approx(8 * factor - full)
            assert row.g16.value == pytest.approx(middle - full)
            assert row.delta_4k.value == row.delta_16k.value == 0
            assert row.delta_full.value == pytest.approx(full - pair)
            assert row.delta_g4.value == pytest.approx(pair - full)
            assert row.delta_g16.value == pytest.approx(pair - full)
            assert row.delta_g16.low == pytest.approx(-row.delta_full.high)
            assert row.delta_vs_random.value == pytest.approx(full - combined[mass, "random"].full.value)
            assert row.delta_vs_contiguous.value == pytest.approx(full - combined[mass, "contiguous"].full.value)


def test_optional_16k_is_reported_only_where_available_and_the_selected_arm_is_used(tmp_path):
    panels = [_panel(tmp_path, "book"), _panel(tmp_path, "code", middle=False)]
    rows = compare(panels, 0.25)
    for row in rows:
        if row.source == "book":
            assert row.g16 is not None
        else:
            assert row.g16 is row.delta_g16 is row.delta_16k is None
        if row.source == "code":
            # The synthetic 0.25 arm has zero correction.
            assert row.full.value == pytest.approx(_oracle(NATIVE, "full", row.expert, row.mass) / 12)


@pytest.mark.parametrize("field", ["token_bits", "checkpoint", "qk", "tokenizer_revision", "prompt_tokens"])
def test_shared_inputs_and_native_model_fingerprints_must_match(tmp_path, field):
    a, b, corpus = _panel(tmp_path, "code")
    rows = list(map(json.loads, b.read_text().splitlines()))
    for r in rows:
        if field == "token_bits" and r["condition"] == "full":
            # Preserve the first loss, total, target and all other metadata.
            r[field][1:] = r[field][1:][::-1]
        elif field == "prompt_tokens" and r["condition"] == "full":
            r[field] -= 1
        elif field in {"checkpoint", "tokenizer_revision", "qk"}:
            r[field] = 0.5 if field == "qk" else "another"
    _save(b, rows)
    with pytest.raises(ValueError, match=r"Different native|Inconsistent models|pinned tokenizer"):
        compare([(a, b, corpus)], 0.125)


def test_cross_panel_model_changes_or_repeated_domains_cannot_be_averaged(tmp_path):
    books = _panel(tmp_path, "book")
    with pytest.raises(ValueError, match="model fingerprints"):
        compare([books, _panel(tmp_path, "code", checkpoint="different")], 0.125)
    with pytest.raises(ValueError, match="disjoint"):
        compare([books, books], 0.125)
