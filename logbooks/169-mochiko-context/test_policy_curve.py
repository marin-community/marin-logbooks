# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .conditional_report import ARMS
from .policy_curve import HELD, fit
from .testing_policy import conditional_panel

ROOT = "cg169-d2048-65k-x16-512-p2048-growing-gb200-aaaa9999"
CHILD = "cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-bbbb9999"
UPDATES = [128, 256, 512, 1024]
TARGET = 2048


@pytest.fixture
def series(tmp_path):
    corpus, path, _ = conditional_panel(tmp_path, "book", "code")
    paths = []
    for i, step in enumerate([*UPDATES, TARGET]):
        run = ROOT if step <= 512 else CHILD
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row["checkpoint"] = f"root/grug/{run}/2026.12.23/checkpoints/step-{222836 + step}"
            # Native gain grows .005 BPB per doubling. Bias adds .004 at 128
            # and loses .001 each doubling. A surprise at verification tests leakage.
            if row["condition"] == "full":
                saving = (0.005 * i + (0.003 if step == TARGET else 0)) * row["n_bytes"]
                row["bits"] -= saving
                row["first_bits"] -= saving
                row["token_bits"][0] -= saving
                bank = row["conditional"]
                extra = (0.004 - 0.001 * i) * row["n_bytes"]
                bank["token_delta_bits"][0][tuple(ARMS).index("blend_0125")] -= extra
                bank["delta_bits"]["blend_0125"] -= extra
        file = tmp_path / f"scores-{step}"
        file.write_text("".join(json.dumps(row) + "\n" for row in (rows if i % 2 else reversed(rows))))
        paths.append(file)
    return (
        dict(
            corpus=corpus,
            series=paths[:-1],
            updates=UPDATES,
            target=TARGET,
            coefficient=0.125,
            parents={CHILD: ROOT},
        ),
        paths[-1],
    )


def test_slope_measures_change_in_policy_advantage_with_paired_documents(series):
    args, _ = series
    rows = {(r.policy, r.reference, r.metric): r for r in fit(**args)}
    native = rows["native", None, "g4"]
    # 3 bits per document across two books (10 bytes) and one package (20 bytes).
    assert native.observed[128].value == pytest.approx((6 / 10 + 3 / 20) / 2)
    assert native.observed[128].low < native.observed[128].high
    assert native.slope_per_doubling.value == pytest.approx(0.005)
    assert native.forecasts["log"].value == pytest.approx(0.395)
    assert rows["native", None, "g16"].forecasts["log"].value == pytest.approx(0.145)
    bias = rows["bias", "native", "g4"]
    slope = bias.slope_per_doubling
    assert (slope.value, slope.low, slope.high) == pytest.approx([-0.001] * 3)
    assert bias.forecasts["last"].value == pytest.approx(0.001)
    assert bias.forecasts["log"].value == pytest.approx(0)
    assert rows["bias", "native", "bpb_full"].slope_per_doubling.value == pytest.approx(0.001)
    assert rows["ensemble", "native", "bpb_4k"].forecasts["power-0.5"].value == 0
    assert all(r.actual is None and r.errors is None for r in rows.values())


def test_verification_preserves_forecasts_including_held_correction_and_pairs_errors(series):
    args, endpoint = series
    blind = fit(**args)
    scored = fit(**args, verify=endpoint)
    assert [r.forecasts for r in blind] == [r.forecasts for r in scored]
    assert [r.slope_per_doubling for r in blind] == [r.slope_per_doubling for r in scored]
    rows = {(r.policy, r.reference): r for r in scored if r.metric == "g4"}
    native = rows["native", None]
    assert native.errors is not None
    assert native.errors["log"].high == pytest.approx(-0.003)
    effect = rows["both", "native"]
    combined = rows["both", None]
    assert combined.forecasts[HELD].value == pytest.approx(native.forecasts["log"].value + effect.observed[1024].value)
    assert combined.errors is not None and combined.log_absolute_error_minus_held is not None
    expected = abs(combined.errors["log"].value) - abs(combined.errors[HELD].value)
    assert combined.log_absolute_error_minus_held.value == pytest.approx(expected)
    assert effect.actual_minus_last is not None and effect.actual is not None
    assert effect.actual_minus_last.value == pytest.approx(effect.actual.value - effect.observed[1024].value)


def test_requires_verified_lineage_and_identical_inputs_even_at_the_endpoint(series):
    args, endpoint = series
    with pytest.raises(ValueError, match="Unverified continuation"):
        fit(**(args | {"parents": {}}))
    with pytest.raises(ValueError, match="at least three"):
        fit(**(args | {"updates": UPDATES[:2], "series": args["series"][:2]}))
    rows = [json.loads(line) for line in endpoint.read_text().splitlines()]
    rows[-1]["prompt_hash"] = "other"
    endpoint.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        fit(**args, verify=endpoint)
