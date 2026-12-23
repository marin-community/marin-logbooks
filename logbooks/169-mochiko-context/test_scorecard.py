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
from .prefix_swap import blocks
from .scaling import SMALL, UPDATES, WEIGHTS
from .scorecard import scorecard
from .test_component_forecast import _scores


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    root = tmp_path_factory.mktemp("scorecard")
    examples = [
        Example(source, uid, {"4k": "s", "full": uid + " s", "swapped": "peer s"}, "é" + uid)
        for source in NATURAL
        for uid in ("a", "bb", "ccc", "dddd")
    ]
    corpus = root / "panel.gz"
    digest = write_panel(corpus, examples)
    offsets = {(ex.source, ex.uid): (-1) ** i * 0.001 for i, group in enumerate(blocks(examples)) for ex in group}
    # Small rungs obey both laws exactly with T=4. Large widths have distinct
    # parent levels and a common jump at 32. The two mixes then miss in opposite
    # directions. _scores adds donor noise that cancels only within intact blocks.
    for size, level in zip((*SMALL, *TARGETS), (0, 0, 0, 1, 2), strict=True):
        parent = 0.020 + 0.004 * level
        _scores(root, examples, digest, size, parent, 0.030)
        for mix, sign, limit in zip(WEIGHTS, (1, -1), (0.005, 0.002), strict=True):
            for step in UPDATES:
                r = 2 / sqrt(4 + step)
                jump = 0.005 if level and step >= 32 else 0.0
                shift = level * sign * {128: 0.001, 256: 0.002}.get(step, 0)
                b = parent + 0.006 * (1 - r) + jump + shift
                d = limit + (0.030 - limit) * r
                _scores(root, examples, digest, size, b, d, mix, step)
                if shift:
                    # Correlated endpoint noise cancels from a paired comparison
                    # of two underpredictions, while each MAE varies across draws.
                    path = root / f"cg169-p16-{size}-16x{mix}-u{step}-a.jsonl"
                    rows = [json.loads(line) for line in path.read_text().splitlines()]
                    for row in rows:
                        if row["condition"] == "full":
                            row["bits"] += offsets[row["source"], row["uid"]]
                    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return {(row.method, row.horizons): row for row in scorecard(root, corpus)}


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
