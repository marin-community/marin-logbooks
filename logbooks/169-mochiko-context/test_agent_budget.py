# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from math import sqrt

import pytest

from .agent_budget import fit
from .agent_score import PANEL_DIGEST

PILOT = "cg169-d1024-65k-x16-128-growing-12345678"
CHILD = "cg169-d1024-65k-x16-1024-growing-from128-22222222"
DONOR = "cg169-d768-65k-x16-384-growing-from128-33333333"
END = "cg169-d768-65k-x16-534-growing-from384-44444444"
DIRECT = "cg169-d2048-65k-x16-4096-direct4k-growing-gb200-55555555"
DIRECT_PILOT = "cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f"
STAGED = "cg169-d2048-65k-x16-512-p2048-growing-gb200-629d81bb"
STAGED_CHILD = "cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148"
TRAINING = (16384, 0.2)
EARLIER = (5632, 0.113)


def _scores(root, run, t, gain, full, *, shifted=False, ramp=None):
    size = run.split("-")[1]
    start = {"d768": 14769, "d1024": 39512, "d2048": 220788}[size]
    if "-p2048-" in run:
        start += 2048
    path = root / f"{run}-u{t}-{ramp[0] if ramp else 0}.jsonl"
    with path.open("w") as stream:
        # Match the public dev cardinalities with synthetic calls and a shared repository effect.
        for uid in range(495):
            repo = uid % 66
            noise = 0.002 * (repo % 5)
            sizes = [425] * (34 if uid < 51 else 33)
            if uid == 0:
                sizes[0] += 6968299 - 16386 * 425
            row = dict(
                dataset_hash=PANEL_DIGEST,
                source="argument",
                uid=str(uid),
                repo=repo,
                size=size,
                stage="ctx65k",
                checkpoint=f"root/{run}/2026.12.23/checkpoints/step-{start + t}",
                max_logit_change=0.0,
                tokens=32000,
                argument_tokens=500,
                common_history=[int(shifted and uid == 0)] + [20000] * (len(sizes) - 1),
                call_bytes=sizes,
            )
            if ramp:
                row.update(qk=1.48, log_scaling_n_floor=ramp[0], log_scaling_alpha=ramp[1], log_scaling_power=1.0)
            for condition, delta in (("4k", gain + noise), ("16k", gain / 2 + noise), ("65k", 0)):
                bits = [n * (full + noise + delta) for n in sizes]
                stream.write(json.dumps(dict(row, condition=condition, call_bits=bits)) + "\n")
    return path


def test_one_anchor_128_to_256_compares_only_increment_and_hold(tmp_path):
    small = "cg169-d768-65k-x16-128-growing-abcdef12"
    donor = (_scores(tmp_path, small, 128, 0.09, 0.53), _scores(tmp_path, DONOR, 256, 0.10, 0.50))
    series = [_scores(tmp_path, PILOT, 128, 0.04, 0.40)]
    actual = _scores(tmp_path, CHILD, 256, 0.06, 0.37)
    gain, full, _ = fit(series, [128], 256, donor=donor, parents={DONOR: small, CHILD: PILOT}, verify=actual)
    assert gain.error is not None and set(gain.error) == {"last", "increment"}
    assert gain.error["last"].value == pytest.approx(-0.02)
    assert gain.error["increment"].value == pytest.approx(-0.01)
    assert full.absolute_error_minus_last is not None
    assert full.absolute_error_minus_last["increment"].high == pytest.approx(-0.03)


def test_two_point_forecast_transfers_resumed_increment_with_joint_repository_draws(tmp_path):
    series = [_scores(tmp_path, PILOT, 128, 0.04, 0.40), _scores(tmp_path, CHILD, 256, 0.06, 0.37)]
    donor = (_scores(tmp_path, DONOR, 256, 0.10, 0.50), _scores(tmp_path, END, 512, 0.11, 0.48))
    parents = {CHILD: PILOT, END: DONOR}
    with pytest.raises(ValueError, match="Unverified donor continuation"):
        fit(series, [128, 256], 512, donor=donor, parents={CHILD: PILOT})
    blind = fit(series, [128, 256], 512, donor=donor, parents=parents)
    actual = _scores(tmp_path, CHILD, 512, 0.07, 0.35)
    rows = fit(series, [128, 256], 512, donor=donor, parents=parents, verify=actual)
    assert [r.forecast for r in blind] == [r.forecast for r in rows]
    gain, full, recent = rows
    assert gain.forecast["last"].high > gain.forecast["last"].low
    assert gain.forecast_change["log"].value == pytest.approx(0.02)
    assert gain.forecast_change["power-0.5"].value == pytest.approx(0.02 / sqrt(2))
    assert gain.forecast_change["blend"].value == pytest.approx((0.01 + 0.02 / sqrt(2)) / 2)
    assert full.forecast_change["increment"].value == pytest.approx(-0.02)
    assert recent.forecast_change["increment"].value == pytest.approx(-0.01)
    assert gain.error is not None and gain.absolute_error_minus_last is not None
    assert gain.error["log"].value == pytest.approx(0.01)
    # Repository-specific effects cancel only when the donor shares each target draw.
    improvement = gain.absolute_error_minus_last["increment"]
    assert (improvement.value, improvement.low, improvement.high) == pytest.approx([-0.01] * 3)


def test_direct_trajectory_uses_secondary_cap_and_pairs_the_complete_call_history(tmp_path):
    series = [_scores(tmp_path, DIRECT, t, 0.04 + 0.002 * i, 0.40) for i, t in enumerate((512, 1024, 2048))]
    updates = [512, 1024, 2048]
    actual = _scores(tmp_path, DIRECT, 4096, 0.05, 0.39)
    gain, full, _ = fit(series, updates, 4096, verify=actual, condition="16k", start=16384)
    assert gain.cohort["calls"] == 16386 - 495
    assert gain.forecast_change["log"].value == pytest.approx(0.001)
    assert gain.actual_change is not None and full.actual_change is not None
    assert gain.actual_change.value == pytest.approx(0.003)
    assert full.actual_change.value == pytest.approx(-0.01)

    shifted = _scores(tmp_path, DIRECT, 4096, 0.05, 0.39, shifted=True)
    with pytest.raises(ValueError, match="Mismatched calls"):
        fit(series, updates, 4096, verify=shifted, condition="16k", start=16384)


def test_registered_staged_increment_is_distinct_from_smaller_width_transfer(tmp_path):
    updates = [128, 256, 512]
    series = [_scores(tmp_path, DIRECT_PILOT, t, 0.04, 0.40, ramp=TRAINING) for t in updates]
    staged = (
        _scores(tmp_path, STAGED, 512, 0.10, 0.30, ramp=EARLIER),
        _scores(tmp_path, STAGED_CHILD, 1024, 0.11, 0.28, ramp=EARLIER),
    )
    with pytest.raises(ValueError, match="smaller donor"):
        fit(series, updates, 1024, donor=staged)
    blind = fit(series, updates, 1024, staged_donor=staged)
    actual = _scores(tmp_path, DIRECT_PILOT, 1024, 0.052, 0.39, ramp=TRAINING)
    rows = fit(series, updates, 1024, staged_donor=staged, verify=actual)
    assert [r.forecast for r in blind] == [r.forecast for r in rows]
    gain, full, _ = rows
    assert gain.error is not None
    assert gain.error["staged_increment"].value == pytest.approx(-0.002)
    assert full.forecast_change["staged_increment"].value == pytest.approx(-0.02)

    # Both runs also have scores with the opposite attention schedule.
    wrong = [_scores(tmp_path, DIRECT_PILOT, t, 0.04, 0.40, ramp=EARLIER) for t in updates]
    with pytest.raises(ValueError, match="training attention"):
        fit(wrong, updates, 1024, staged_donor=staged)
    wrong_donor = (
        _scores(tmp_path, STAGED, 512, 0.10, 0.30, ramp=TRAINING),
        _scores(tmp_path, STAGED_CHILD, 1024, 0.11, 0.28, ramp=TRAINING),
    )
    with pytest.raises(ValueError, match="earlier inference"):
        fit(series, updates, 1024, staged_donor=wrong_donor)
