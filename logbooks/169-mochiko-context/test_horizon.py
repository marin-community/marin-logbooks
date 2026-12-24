# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
import json
import math

import pytest

from . import exposure
from .horizon import _checkpoint, fit

BASE = "cg169-d768-65k-x1-128-aabb0011"
GROW = "cg169-d768-65k-x16-128-growing-aabb0022"
BASE_MORE = "cg169-d768-65k-x1-384-from128-ccdd0011"
GROW_MORE = "cg169-d768-65k-x16-384-growing-from128-ccdd0022"
UPDATES = [8, 32, 64, 128]


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def panel(tmp_path):
    rows = [
        dict(
            source=domain,
            uid=str(i),
            prompts={"full": f"long {i}", "4k": str(i), "64k": f"medium {i}"},
            target="a" * length,
            needles=2 if domain == "mrcr" else None,
            distance=None,
        )
        for domain in ("book", "code", "agent", "mrcr")
        for i, length in enumerate((1, 3))
    ]
    corpus = tmp_path / "panel.jsonl.gz"
    with gzip.open(corpus, "wt") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    return corpus


def _scores(corpus, run, update, *, bonus=0.0, qk=None, log_scale=None, wrong_prompt=False, handoff=None):
    _, size, phase, weight, *_ = run.split("-")
    start = handoff
    if start is None:
        start = {
            ("d512", "16k"): 3930,
            ("d512", "65k"): 5083,
            ("d768", "65k"): 14769,
            ("d768", "262k"): 15303,
            ("d2048", "65k"): 222836,
            ("d2048", "262k"): 224884,
        }[size, phase]
    text = gzip.decompress(corpus.read_bytes()).decode()
    path = corpus.parent / f"{run}-u{update}.jsonl"
    with path.open("w") as f:
        for line in text.splitlines():
            doc = json.loads(line)
            i = int(doc["uid"])
            gain = 0.10 + i * 0.04 - 0.12 / math.sqrt(update) + bonus
            if doc["source"] == "mrcr":
                gain += 0.30
            if weight == "x16":
                gain += 0.03 if size == "d512" else 0.02
            length = len(doc["target"])
            for condition, prompt in doc["prompts"].items():
                bpb = 1.0 + i - (gain if condition == "full" else 0.0)
                if condition == "64k":
                    bpb -= 0.05
                row = dict(
                    uid=doc["uid"],
                    source=doc["source"],
                    condition=condition,
                    size=size,
                    stage=f"ctx{phase}",
                    checkpoint=f"root/grug/{run}/2026.12.23/checkpoints/step-{start + update}",
                    qk=qk,
                    bits=bpb * length,
                    n_bytes=length,
                    n_tokens=1,
                    target_hash=_hash(doc["target"]),
                    prompt_hash=_hash("changed" if wrong_prompt else prompt),
                    dataset_hash=_hash(text),
                    distance=None,
                    needles=doc["needles"],
                    greedy_exact=None,
                )
                if log_scale:
                    row["log_scaling_n_floor"], row["log_scaling_alpha"], row["log_scaling_power"] = log_scale
                f.write(json.dumps(row) + "\n")
    return path


def _gain(rows, series, reference=None, domain="book_code", model="power-0.5"):
    (result,) = [
        row
        for row in rows
        if (row.series, row.reference, row.domain, row.metric, row.model) == (series, reference, domain, "gain", model)
    ]
    return result


def test_direct_schedule_uses_the_4k_step_and_rejects_mixed_parents(panel):
    run = "cg169-d768-65k-x4-768-direct4k-ea09aa31"
    paths = [_scores(panel, run, t, handoff=11420) for t in UPDATES]
    result = _gain(fit({"direct": paths}, panel, UPDATES, 384), "direct")
    assert result.forecast.value == pytest.approx(0.13 - 0.12 / math.sqrt(384))
    mixed = run.replace("-direct4k", "-direct4k-p256")
    with pytest.raises(ValueError, match="exactly one 4K handoff"):
        fit({"direct": [_scores(panel, mixed, t, handoff=11420) for t in UPDATES]}, panel, UPDATES, 384)


def test_262k_continuation_uses_the_65k_endpoint_and_effective_attention(panel):
    pilot = "cg169-d768-262k-x4-32-growing-c36838b6"
    resumed = "cg169-d768-262k-x4-95-growing-from32-33ba415f"
    scaling = (65_536, 0.2, 1.0)
    updates = [8, 16, 32]
    paths = [_scores(panel, pilot, t, log_scale=scaling) for t in updates]
    last = _scores(panel, resumed, 95, qk=1.66, log_scale=scaling)
    metadata = _checkpoint(last)
    assert metadata.stage == "ctx262k" and metadata.resumed_at == 32 and metadata.update == 95
    assert metadata.recipe == ("x4", "-growing")
    kwargs = dict(verification={"grow": last}, parents={resumed: pilot})
    forecast = _gain(fit({"grow": paths}, panel, updates, 95, **kwargs), "grow")
    assert forecast.actual.value == pytest.approx(0.13 - 0.12 / math.sqrt(95))
    beyond = _gain(fit({"grow": paths}, panel, updates, 95, condition="64k", **kwargs), "grow")
    assert beyond.forecast.value == pytest.approx(0.08 - 0.12 / math.sqrt(95))
    assert beyond.actual.value == pytest.approx(beyond.forecast.value)
    _scores(panel, resumed, 95, qk=1.66, log_scale=(65_536, 0.1, 2.0))
    with pytest.raises(ValueError, match="Changed attention"):
        fit({"grow": paths}, panel, updates, 95, **kwargs)
    unsupported = _scores(panel, pilot.replace("d768", "d2048"), 8, handoff=295_863)
    with pytest.raises(ValueError, match="no published 65K parent"):
        _checkpoint(unsupported)


def test_d2048_262k_forecast_tracks_the_staged_endpoint_across_resumption(panel):
    pilot = "cg169-d2048-262k-x16-32-s224884-inherit-gb200-e06c562e"
    resumed = "cg169-d2048-262k-x16-128-s224884-inherit-gb200-from32-74b57db0"
    settings = dict(qk=1.48, log_scale=(16_384, 0.2, 1.0))
    updates = [8, 16, 32, 64]
    prefix = [_scores(panel, pilot if t <= 32 else resumed, t, **settings) for t in updates]
    last = _scores(panel, resumed, 128, **settings)
    rows = fit(
        {"inherit": prefix},
        panel,
        updates,
        128,
        condition="64k",
        verification={"inherit": last},
        parents={resumed: pilot},
    )
    result = _gain(rows, "inherit")
    assert result.forecast.value == pytest.approx(0.10 - 0.12 / math.sqrt(128))
    assert result.actual.value == pytest.approx(result.forecast.value)
    for invalid in (pilot.replace("s224884", "s295863"), pilot.replace("d2048", "d768")):
        with pytest.raises(ValueError, match="Unknown staged"):
            _checkpoint(_scores(panel, invalid, 8, **settings))
    with pytest.raises(ValueError, match="outside the training segment"):
        _checkpoint(_scores(panel, pilot, 8, handoff=295_863, **settings))


def test_direct_65k_parents_keep_their_optimizer_age_and_never_pool_with_staged(panel):
    settings = dict(qk=1.48, log_scale=(16_384, 0.2, 1.0))
    pilot = "cg169-d768-262k-x16-95-direct65-inherit-0a0b0c0d"
    updates = [8, 16, 32]
    paths = [_scores(panel, pilot, t, handoff=11_676, **settings) for t in updates]
    score = _scores(panel, pilot, 95, handoff=11_676, **settings)
    _, _, gain = exposure.fit(paths, panel, updates, 95, verify=score)
    assert gain.handoff == 11_676
    assert 0.047 < gain.exposure[8] / 8 < 0.048
    assert gain.actual.value == pytest.approx(gain.forecast["inverse_root"].value)

    # Identical absolute steps on the largest rung belong to two different histories.
    direct = "cg169-d2048-262k-x16-128-direct65-inherit-gb200-0a0b0c0d"
    staged = "cg169-d2048-262k-x16-128-s224884-inherit-gb200-74b57db0"
    prefix = [_scores(panel, direct, t, **settings) for t in updates]
    with pytest.raises(ValueError, match="Changed recipe"):
        exposure.fit(prefix, panel, updates, 128, verify=_scores(panel, staged, 128, **settings))


def test_joint_forecasts_hold_verification_out_and_transfer_only_the_small_rung_effect(panel):
    series = {"base": [_scores(panel, BASE, t) for t in UPDATES], "grow": [_scores(panel, GROW, t) for t in UPDATES]}
    donors = {
        "base": [_scores(panel, "cg169-d512-65k-x1-128-00000001", 128)],
        "grow": [_scores(panel, "cg169-d512-65k-x16-128-growing-00000002", 128)],
    }
    blind = fit(series, panel, UPDATES, 384, donors=donors)
    base = _gain(blind, "base")
    assert base.forecast.value == pytest.approx(0.13 - 0.12 / math.sqrt(384))
    assert base.forecast.low < base.forecast.high
    assert _gain(blind, "base", domain="mrcr").forecast.value == pytest.approx(base.forecast.value + 0.30)
    assert all(r.actual is None and r.error is None for r in blind)

    results = fit(
        series,
        panel,
        UPDATES,
        384,
        donors=donors,
        verification={"base": _scores(panel, BASE_MORE, 384), "grow": _scores(panel, GROW_MORE, 384, bonus=0.003)},
        parents={BASE_MORE: BASE, GROW_MORE: GROW},
    )
    assert [r.forecast for r in results] == [r.forecast for r in blind]
    assert _gain(results, "base").absolute_error_minus_last.high < 0
    # Each document has the same treatment effect. Independent arm bootstraps
    # would introduce spurious uncertainty from the different document losses.
    contrast = _gain(results, "grow", "base")
    assert contrast.forecast.value == pytest.approx(0.02)
    assert contrast.actual_change.low == pytest.approx(0.003)
    assert (contrast.error.low, contrast.error.high) == pytest.approx((-0.003, -0.003))
    transferred = _gain(results, "grow", "base", model="carry-effect-d512-u128")
    assert transferred.error.value == pytest.approx(0.007)


def test_16k_continuation_inside_calibration_has_all_three_domains(panel):
    root = "cg169-d512-16k-x1-64-abcdef12"
    more = "cg169-d512-16k-x1-256-from64-abcdef13"
    paths = [_scores(panel, root if t <= 64 else more, t) for t in UPDATES]
    rows = fit({"run": paths}, panel, UPDATES, 256, parents={more: root})
    assert _gain(rows, "run", domain="natural").forecast.value == pytest.approx(0.13 - 0.12 / 16)


def test_wrong_parent_or_transition_and_shifted_doses_are_rejected(panel):
    paths = [_scores(panel, BASE, t) for t in UPDATES]
    outcome = {"base": _scores(panel, BASE_MORE, 384)}
    for parents in ({}, {BASE_MORE: GROW}):
        with pytest.raises(ValueError, match="Unverified continuation"):
            fit({"base": paths}, panel, UPDATES, 384, verification=outcome, parents=parents)
    wrong = BASE_MORE.replace("from128", "from64")
    with pytest.raises(ValueError, match="Unverified continuation"):
        fit(
            {"base": paths},
            panel,
            UPDATES,
            384,
            verification={"base": _scores(panel, wrong, 384)},
            parents={wrong: BASE},
        )
    with pytest.raises(ValueError, match="Expected update"):
        fit({"base": paths}, panel, [t + 1 for t in UPDATES], 384)


def test_settings_and_panel_must_match_at_verification(panel):
    paths = [_scores(panel, BASE, t) for t in UPDATES]
    for options, message in (({"qk": 1.48}, "Changed attention"), ({"wrong_prompt": True}, "Different evaluation")):
        with pytest.raises(ValueError, match=message):
            fit(
                {"base": paths},
                panel,
                UPDATES,
                384,
                verification={"base": _scores(panel, BASE_MORE, 384, **options)},
                parents={BASE_MORE: BASE},
            )


@pytest.mark.parametrize(
    ("run", "parent"),
    [("cg169-d2048-65k-x4-128-p2048-gb200-769e30cc", 2048), ("cg169-d512-65k-x4-184-p1153-a5c2447e", 1153)],
)
def test_pilot_handoff_measures_updates_from_the_actual_parent(panel, run, parent):
    prefix = [_scores(panel, run, n) for n in (8, 32, 64)]
    rows = fit({"trial": prefix}, panel, [8, 32, 64], 128)
    assert _gain(rows, "trial").forecast.value == pytest.approx(0.13 - 0.12 / math.sqrt(128))
    other = _scores(panel, run.replace(f"p{parent}", "p512"), 32)
    with pytest.raises(ValueError, match="outside the training segment"):
        fit({"trial": [prefix[0], other]}, panel, [8, 32], 128)


def test_transfer_learns_changes_at_the_same_two_doses_and_verifies_both_lineages(panel):
    donor_run = "cg169-d512-65k-x16-128-growing-aabb1234"
    donor_more = "cg169-d512-65k-x16-184-growing-from128-aabb1235"
    ref = "cg169-d512-65k-x1-184-aabb1236"
    paths = {"base": [_scores(panel, BASE, t) for t in UPDATES], "candidate": [_scores(panel, GROW, t) for t in UPDATES]}
    starts = {"base": [_scores(panel, ref, 128)], "candidate": [_scores(panel, donor_run, 128)]}
    ends = {"base": _scores(panel, ref, 184), "candidate": _scores(panel, donor_more, 184, bonus=0.006)}
    kwargs = dict(donors=starts, donor_ends=ends, parents={donor_more: donor_run})
    forecasts = fit(paths, panel, UPDATES, 184, **kwargs)
    # Donor effect .030 -> .036. The target effect starts at .020.
    delta = _gain(forecasts, "candidate", "base", model="increment-d512-u128")
    assert (delta.forecast.low, delta.forecast.high) == pytest.approx((0.026, 0.026))
    assert _gain(forecasts, "candidate", "base", model="blend-d512-u128").forecast.value == pytest.approx(0.023)
    checked = fit(
        paths,
        panel,
        UPDATES,
        184,
        donors=starts,
        donor_ends=ends,
        verification={"base": _scores(panel, BASE_MORE, 184), "candidate": _scores(panel, GROW_MORE, 184, bonus=0.006)},
        parents={donor_more: donor_run, BASE_MORE: BASE, GROW_MORE: GROW},
    )
    result = _gain(checked, "candidate", "base", model="increment-d512-u128")
    assert result.forecast == delta.forecast
    assert result.error.value == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="Unverified continuation"):
        fit(paths, panel, UPDATES, 184, donors=starts, donor_ends=ends)
    with pytest.raises(ValueError, match="Expected update"):
        fit(paths, panel, UPDATES, 256, **kwargs)


def test_increment_after_a_donor_restart_uses_only_the_matched_interval(panel):
    first = "cg169-d512-65k-x16-64-growing-132abcd0"
    second = "cg169-d512-65k-x16-184-growing-from64-132abcd1"
    series = {"trial": [_scores(panel, GROW, t) for t in UPDATES]}
    donors = {"trial": [_scores(panel, first, 64, bonus=0.1), _scores(panel, second, 128)]}
    ends = {"trial": _scores(panel, second, 184, bonus=0.006)}
    with pytest.raises(ValueError, match="Unverified continuation"):
        fit(series, panel, UPDATES, 184, donors=donors, donor_ends=ends)
    result = fit(series, panel, UPDATES, 184, donors=donors, donor_ends=ends, parents={second: first})
    forecast = _gain(result, "trial", model="increment-d512-u128")
    expected_change = 0.006 + 0.12 * (128**-0.5 - 184**-0.5)
    assert forecast.forecast_change.value == pytest.approx(expected_change)
