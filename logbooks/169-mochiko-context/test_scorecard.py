# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from math import sqrt

import numpy as np
import pytest

from .analysis import NATURAL
from .component_forecast import TARGETS
from .corpus import Example
from .long_agents import write_panel
from .prefix_swap import _hash, blocks
from .scaling import SMALL, UPDATES, WEIGHTS
from .scorecard import scorecard


def _panel(root):
    examples = [
        Example(source, uid, {"4k": "s", "full": uid + " s", "swapped": "peer s"}, "é" + uid)
        for source in NATURAL
        for uid in ("a", "bb", "ccc", "dddd")
    ]
    corpus = root / "panel.gz"
    digest = write_panel(corpus, examples)
    groups = list(blocks(examples))

    def scores(size, benefit, cost, mix=0, step=0, *, noise=0.0):
        job = f"16x{mix}-u{step}" if step else "4q148"
        suffix = "b" if not step and size == "d1024" else "a"
        original = root / f"cg169-{'p' if step else 'e'}16-{size}-{job}-{suffix}.jsonl"
        exchanged = root / f"cg169-s16-{size}-{job}-a.jsonl"
        with original.open("w") as base, exchanged.open("w") as swap:
            for i, group in enumerate(groups):
                for j, ex in enumerate(group):
                    length = len(ex.target.encode())
                    # Block-level noise moves G. Within-pair noise cancels from
                    # the benefit and cost only when donors stay together.
                    losses = {
                        "4k": length * (2 - cost),
                        "full": length * (2 - benefit) + (-1) ** i * noise,
                        "swapped": length * 2 + (-1) ** j,
                    }
                    for name, bits in losses.items():
                        row = dict(
                            size=size,
                            stage="ctx16k" if step else "ctx4k",
                            qk=None if step else 1.48,
                            checkpoint=f"/cg169-{size}-16k-x{mix}-256-test/step-{1000 + step}",
                            source=ex.source,
                            uid=ex.uid,
                            condition=name,
                            dataset_hash=digest if name == "swapped" else "original",
                            prompt_hash=_hash(ex.prompts[name]),
                            prompt_tokens=4 if name == "4k" else 16,
                            target_hash=_hash(ex.target),
                            n_bytes=length,
                            n_tokens=1,
                            bits=bits,
                        )
                        stream = swap if name == "swapped" else base
                        stream.write(json.dumps(row) + "\n")

    return corpus, scores


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    root = tmp_path_factory.mktemp("scorecard")
    corpus, scores = _panel(root)
    # Small rungs obey both laws exactly with T=4. Large widths have distinct
    # parent levels and a common jump at 32. The two mixes then miss in opposite
    # directions. Both endpoints share block-level noise across runs.
    for size, level in zip((*SMALL, *TARGETS), (0, 0, 0, 1, 2), strict=True):
        parent = 0.020 + 0.004 * level
        scores(size, parent, 0.030)
        for mix, sign, limit in zip(WEIGHTS, (1, -1), (0.005, 0.002), strict=True):
            for step in UPDATES:
                r = 2 / sqrt(4 + step)
                jump = 0.005 if level and step >= 32 else 0.0
                shift = level * sign * {128: 0.001, 256: 0.002}.get(step, 0)
                b = parent + 0.006 * (1 - r) + jump + shift
                d = limit + (0.030 - limit) * r
                scores(size, b, d, mix, step, noise=0.001 if shift else 0)
    return {(row.method, row.horizons): row for row in scorecard(root, corpus)}


def test_matching_donor_means_preserve_the_shared_document_shift_in_every_draw(tmp_path):
    corpus, scores = _panel(tmp_path)
    for size in (*SMALL, *TARGETS):
        scores(size, 0.04, 0.02)
        for mix, limit in ((1, 0.02), (16, 0.06)):
            for step in UPDATES:
                if size in SMALL:
                    # Only the three 256 endpoints average to the desired limit.
                    offset = {"d512": -0.009, "d768": 0.003, "d1024": 0.006}[size]
                    gain = limit + offset if step == 256 else 0.10
                else:
                    anchor = 0.01 if size == "d1536" else 0.09
                    gain = limit + (anchor - limit) * sqrt(32 / step)
                scores(size, gain + 0.02, 0.02, mix, step, noise=0.001)
    rows = {(r.method, r.horizons): r for r in scorecard(tmp_path, corpus)}
    matching = rows["mixture_asymptote", (128, 256)]
    # Freezing A at its point estimate would introduce spurious bootstrap error.
    assert matching.mae.high == pytest.approx(0.0, abs=1e-12)
    assert rows["common_asymptote", (128,)].mae.value == pytest.approx(0.010)
    assert rows["common_asymptote", (256,)].mae.value == pytest.approx(0.020 * (1 - 1 / sqrt(8)))
    assert matching.minus_common_asymptote.high == pytest.approx(-0.015 + 0.010 / sqrt(8))


def test_paired_errors_distinguish_blind_from_calibrated_and_average_absolute_losses(results):
    both = (128, 256)
    row = results["component_after_32", both]
    assert row.forecasts == 8
    assert results["component_after_32", (128,)].mae.value == pytest.approx(0.0015)
    assert results["component_after_32", (256,)].mae.value == pytest.approx(0.003)
    assert row.mae.value == pytest.approx(0.00225)
    assert results["component", both].mae.value == pytest.approx(0.005)
    assert results["carry_width", both].mae.value == pytest.approx(0.011)
    assert results["log_size", both].mae.value == pytest.approx(0.011)
    remaining = np.mean([sqrt(36 / (4 + step)) for step in both])
    calibrated = results["recovery_after_32", both]
    assert calibrated.mae.low < calibrated.mae.high
    assert row.minus_recovery_after_32.value == pytest.approx(0.00225 - 0.011 * (1 - remaining))
    diff = calibrated.minus_carry_width
    assert [diff.low, diff.value, diff.high] == pytest.approx([-0.011 * remaining] * 3)


def test_late_anchor_methods_have_only_four_forecasts_at_256(results):
    for method in ("carry_128", "inverse_root"):
        assert (method, (128, 256)) not in results
        assert (method, (128,)) not in results
    row = results["inverse_root", (256,)]
    assert row.forecasts == 4
    # Independent least-squares fit on each of the four target prefixes.
    x = 1 / np.sqrt([8, 32, 128, 256])
    errors, holds = [], []
    for level in (1, 2):
        for sign, limit in ((1, 0.005), (-1, 0.002)):
            r = 2 / np.sqrt(4 + np.array(UPDATES))
            gain = 0.020 + 0.004 * level + 0.006 * (1 - r) - limit - (0.030 - limit) * r
            gain[1:] += 0.005
            gain[2:] += sign * level * np.array([0.001, 0.002])
            fit = np.polyfit(x[:3], gain[:3], 1)
            errors.append(abs(np.polyval(fit, x[3]) - gain[3]))
            holds.append(abs(gain[2] - gain[3]))
    assert row.mae.value == pytest.approx(np.mean(errors))
    assert row.minus_carry_128.value == pytest.approx(np.mean(errors) - np.mean(holds))
