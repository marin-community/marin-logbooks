# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from math import sqrt

import numpy as np
import pytest

from .analysis import NATURAL
from .component_forecast import forecast
from .corpus import Example
from .long_agents import write_panel
from .prefix_swap import _hash, blocks
from .scaling import SMALL, UPDATES, WEIGHTS


def _scores(root, examples, digest, size, benefit, cost, mix=0, step=0):
    tag = f"16x{mix}-u{step}" if step else "4q148"
    suffix = "b" if not step and size == "d1024" else "a"
    base = root / f"cg169-{'p' if step else 'e'}16-{size}-{tag}-{suffix}.jsonl"
    swap = root / f"cg169-s16-{size}-{tag}-a.jsonl"
    with base.open("w") as normal, swap.open("w") as control:
        for group in blocks(examples):
            for i, ex in enumerate(group):
                length = len(ex.target.encode())
                # Opposing offsets cancel only when the donor pair stays together.
                bits = {"4k": length * (2 - cost), "full": length * (2 - benefit), "swapped": length * 2 + (-1) ** i}
                for name, loss in bits.items():
                    row = dict(
                        size=size,
                        checkpoint=f"/cg169-{size}-16k-x{mix}-256-test/step-{1000 + step}",
                        stage="ctx16k" if step else "ctx4k",
                        qk=None if step else 1.48,
                        dataset_hash=digest if name == "swapped" else "original",
                        source=ex.source,
                        uid=ex.uid,
                        condition=name,
                        n_bytes=length,
                        n_tokens=1,
                        target_hash=_hash(ex.target),
                        prompt_hash=_hash(ex.prompts[name]),
                        prompt_tokens=4 if name == "4k" else 16,
                        bits=loss,
                    )
                    stream = control if name == "swapped" else normal
                    stream.write(json.dumps(row) + "\n")


def test_forecast_and_calibration_depend_only_on_observed_prefix_of_target_run(tmp_path):
    examples = [
        Example(source, uid, {"4k": "s", "full": uid + " s", "swapped": "peer s"}, "é" + uid)
        for source in NATURAL
        for uid in ("a", "bb", "ccc", "dddd")
    ]
    corpus = tmp_path / "panel.gz"
    digest = write_panel(corpus, examples)
    for i, size in enumerate(SMALL):
        initial_b, initial_d = 0.020 + 0.005 * i, 0.018 - 0.004 * i
        _scores(tmp_path, examples, digest, size, initial_b, initial_d)
        for mix, limit in zip(WEIGHTS, (0.005, 0.002), strict=True):
            for step in UPDATES:
                fraction = 2 / sqrt(4 + step)
                b = initial_b + 0.006 * (1 - fraction)
                d = limit + (initial_d - limit) * fraction
                _scores(tmp_path, examples, digest, size, b, d, mix, step)

    # No target pilot exists. Its starting B is well above the training rungs.
    _scores(tmp_path, examples, digest, "d2048", 0.050, 0.062)
    args = tmp_path, corpus, "d2048", 16
    _, rows = forecast(*args)
    endpoint = rows[-1]
    expected = 0.056 - 0.002 - 0.066 / sqrt(65)
    gain = endpoint.prediction["gain"]
    np.testing.assert_allclose([gain.value, gain.low, gain.high], expected, rtol=1e-10, atol=1e-12)
    assert endpoint.prediction["delta_gain"].value == pytest.approx(expected + 0.012)

    # Deliberate departure from the curve. Carry the B offset, shrink the D offset.
    _scores(tmp_path, examples, digest, "d2048", 0.047, 0.026, 16, 32)
    _, calibrated = forecast(*args, calibrated=True)
    assert [row.steps for row in calibrated] == [128, 256]
    expected_b = 0.047 + 0.006 * (1 / 3 - 1 / sqrt(65))
    expected_d = 0.002 + 0.024 * 3 / sqrt(65)
    assert calibrated[-1].prediction["benefit"].value == pytest.approx(expected_b)
    assert calibrated[-1].prediction["distractor_cost"].value == pytest.approx(expected_d)

    # Verification requests just one outcome. The run has no step 8 or 128 scores.
    _scores(tmp_path, examples, digest, "d2048", 0.048, 0.009, 16, 256)
    _, (report,) = forecast(*args, calibrated=True, verify=True, updates=(256,))
    assert report.prediction == calibrated[-1].prediction
    assert report.error is not None and report.carry_error is not None
    assert report.error["gain"].value == pytest.approx(expected_b - expected_d - 0.039)
    assert report.carry_error["gain"].value == pytest.approx(0.021 - 0.039)
