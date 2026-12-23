# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from .dose import check_run, extrapolate


def test_power_forecast_traces_plateau_and_shared_document_effect():
    updates = [8, 32, 128]
    offset = np.array([0.008, -0.002, 0.003])[:, None]
    curve = 0.03 - 0.07 / np.sqrt(updates)[None, :] + offset
    fits = extrapolate(updates, 256, curve)
    expected = 0.03 - 0.07 / 16 + offset[:, 0]
    np.testing.assert_allclose(fits["power-0.5"], expected, atol=1e-12)
    assert np.all(fits["last"] < expected)
    assert np.all(fits["log"] > expected)


def test_mislabeled_dose_or_changed_attention_is_not_a_learning_curve(tmp_path):
    early, late = tmp_path / "early", tmp_path / "late"
    row = {"checkpoint": "run/checkpoints/step-101", "stage": "ctx16k", "size": "d512"}
    early.write_text(json.dumps(row))
    for end in (
        dict(row, checkpoint="run/checkpoints/step-114"),
        dict(row, checkpoint="run/checkpoints/step-111", log_scaling_n_floor=4608),
        dict(row, checkpoint="other/checkpoints/step-111"),
    ):
        late.write_text(json.dumps(end))
        with pytest.raises(ValueError, match="different runs"):
            check_run([early, late], [1, 11])
