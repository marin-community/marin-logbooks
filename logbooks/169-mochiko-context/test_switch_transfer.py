# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .matched_continuation import DIRECT_65K, MATCHED_PILOTS, offsets
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .split_plan import FRACTIONAL_MATCHED, FRACTIONAL_SPLIT, FRACTIONAL_TARGETS, SPLIT_PILOTS, fractional_steps
from .switch_transfer import fit
from .switch_weight import SwitchWeight
from .switch_weight_effect import fit as fit_weight
from .temporal_mean import TemporalMean, aligned_split_steps
from .testing_policy import ordinary_panel


@pytest.fixture
def experiment(tmp_path):
    panels, templates = {}, {}
    for group in ("cross", "fresh"):
        panels[group] = {}
        for tag in GROUPS[group]:
            directory = tmp_path / tag
            directory.mkdir()
            source = PANELS[tag][0]
            caps = {cap: [1] for cap in HISTORY_GRID}
            tokens = "é" if source == "code" else "w"
            path, corpus = ordinary_panel(directory, [(source, "a", tokens, caps), (source, "b", tokens * 3, caps)])
            rows = list(map(json.loads, path.read_text().splitlines()))
            panels[group][tag] = Panel(corpus, rows[0]["dataset_hash"])
            templates[tag] = rows

    def score(size, treatment, *, group="cross", fixed=False, mismatch=False, light=False, control_shift=0.0):
        target = 64 if fixed else FRACTIONAL_TARGETS[size]
        matched = MATCHED_PILOTS[size] if fixed else FRACTIONAL_MATCHED[size]
        split = SPLIT_PILOTS[size, 64] if fixed else FRACTIONAL_SPLIT[size]
        if fixed:
            first = [DIRECT_65K[size][1] + n for n in offsets(size)[:4]]
            end = aligned_split_steps(size, target)[-1]
        else:
            first = list(fractional_steps(size, split=False))
            end = fractional_steps(size, split=True)[-1]
        for tag in panels[group]:
            source = PANELS[tag][0]
            for arm in ("65matchedmean", "262x16splitalignedmean"):
                changed = arm.startswith("262")
                runs = [(matched, step) for step in first]
                if changed:
                    runs[-1] = (split, end)
                version = "bad" if changed and mismatch else "good"
                mean = TemporalMean(
                    tuple(Endpoint(_checkpoint("grug/" + run, u), f"{version}-{u}", "master_params") for run, u in runs)
                )
                meta = SwitchWeight(mean).metadata() if light else mean.metadata()
                if light:
                    arm = arm.replace("mean", "lightmean")
                path = tmp_path / f"cg169-{tag}-{size}-{arm}-u{target}-a.jsonl"
                with path.open("w") as stream:
                    rows = templates[tag]
                    for row in (reversed(rows) if changed else rows):
                        scale = 4 if row["uid"] == "a" else 0
                        delta = scale * (control_shift + (treatment if changed else 0))
                        full = row["condition"] == "full"
                        if full:
                            delta = -delta * (3 if source == "code" else 1)
                        elif row["condition"] != "16k":
                            delta = 0
                        stream.write(
                            json.dumps(
                                dict(
                                    row,
                                    **meta,
                                    bits=(1 + delta) * row["n_bytes"],
                                    size=size,
                                    stage="ctx262k",
                                    qk=1.48,
                                    log_scaling_n_floor=16384,
                                    log_scaling_alpha=0.2,
                                    log_scaling_power=1.0,
                                )
                            )
                            + "\n"
                        )

    return panels, score


def test_verified_outcomes_keep_three_width_forecasts_and_paired_contrasts(experiment, tmp_path):
    panels, score = experiment
    for i, size in enumerate(("d768", "d1024", "d1536"), 1):
        score(size, 0.0001 * i)
        score(size, 0.0007, fixed=True)
    before = fit(tmp_path, panels["cross"], "d2048")
    # All arms move the same low-byte document. For example, on code the
    # unit effect is 4 * (1/4) * 3. Domain averaging gives a factor of two.
    assert before.forecast["scaled_mean"].delta["book_code"]["G64"].value == pytest.approx(0.0004)
    assert before.forecast["fixed_mean"].delta["code"]["full"].value == pytest.approx(-0.0021)
    assert before.forecast["nearest"].delta["book"]["full"].value == pytest.approx(-0.0003)
    assert before.forecast["log_width"].delta["book_code"]["G64"].value > 0.0006
    score("d2048", 0.0002)
    one = fit(tmp_path, panels["cross"], "d2048", ("scaled",))
    assert one.forecast == before.forecast
    assert one.actual["scaled"].improved["both_sources"].passed
    assert one.errors["book_code"]["scaled_mean"].max_error.high == pytest.approx(0, abs=1e-14)
    score("d2048", 0.0008, fixed=True)
    both = fit(tmp_path, panels["cross"], "d2048", ("fixed", "scaled"))
    assert both.forecast == before.forecast
    assert not both.actual["fixed"].improved["both_sources"].passed
    assert both.difference_of_effects.delta["book_code"]["G64"].value == pytest.approx(-0.0012)


def test_replication_keeps_calibration_fixed_and_resamples_only_new_documents(experiment, tmp_path):
    panels, score = experiment
    score("d768", 0.0001)
    score("d768", 0.0007, fixed=True)
    before = fit(tmp_path, panels["cross"], "d1024")
    score("d1024", 0.0001, group="fresh")
    result = fit(tmp_path, panels["cross"], "d1024", ("scaled",), fresh=panels["fresh"])
    assert result.forecast == before.forecast
    err = result.errors["book"]["scaled_mean"]
    assert err.max_error.value == pytest.approx(0, abs=1e-14)
    assert err.max_error.high > 0.0001


def test_controls_and_switch_must_share_the_same_three_weight_manifests(experiment, tmp_path):
    panels, score = experiment
    score("d768", 0.0001, mismatch=True)
    with pytest.raises(ValueError, match="shared checkpoint"):
        fit(tmp_path, panels["cross"], "d768", ("scaled",))


@pytest.mark.parametrize("size,policy,group", [("d1024", "fixed", "cross"), ("d1536", "scaled", "fresh")])
def test_weight_forecast_uses_uniform_scores_and_disentangles_a_worse_control(experiment, tmp_path, size, policy, group):
    panels, score = experiment
    score(size, 0.0006, group=group, fixed=policy == "fixed")
    before = fit_weight(tmp_path, panels[group], size, policy)
    assert before.forecast["half"].delta["code"]["G64"].value == pytest.approx(0.0009)
    assert not before.actual
    score(size, 0.0003, group=group, fixed=policy == "fixed", light=True, control_shift=-0.0004)
    after = fit_weight(tmp_path, panels[group], size, policy, verify=True)
    assert after.forecast == before.forecast
    assert after.errors["book_code"]["half"].max_error.high == pytest.approx(0, abs=1e-14)
    assert after.actual["switch_vs_reweighted_control"].improved["both_sources"].passed
    assert not after.actual["switch_vs_uniform_control"].improved["both_sources"].passed
    assert after.actual["change_in_control"].delta["book_code"]["full"].value == pytest.approx(0.0008)
    assert after.actual["change_in_effect"].delta["code"]["G64"].value == pytest.approx(-0.0009)


def test_weight_check_rejects_a_changed_source_even_with_a_valid_weighted_identity(experiment, tmp_path):
    panels, score = experiment
    score("d1536", 0.0006)
    score("d1536", 0.0003, light=True, mismatch=True)
    with pytest.raises(ValueError, match="shared checkpoint"):
        fit_weight(tmp_path, panels["cross"], "d1536", "scaled", verify=True)
