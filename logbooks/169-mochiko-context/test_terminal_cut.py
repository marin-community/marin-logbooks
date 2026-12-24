# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict, replace

import pytest

from .chunk_boundary import HALF_CUT_PILOTS, LONG_CUT_PILOTS, TERMINAL_CUT_PILOTS
from .direct_262 import DIRECT_END, PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .terminal_cut import _select, fit
from .testing_policy import ordinary_panel
from .train import DIRECT_65K

WINDOWS = {
    "d768": (16, 32, 64, 95),
    "d1024": (32, 64, 128, 254),
    "d1536": (128, 256, 512, 754),
    "d2048": (32, 64, 128, 256),
}
LAST = (256, 512, 1024, 1833)


def _archive(root, *, common=None, half=None, changed_digest=False):
    panels, templates = {}, {}
    for tag in (*GROUPS["cross"], *GROUPS["fresh"]):
        folder = root / tag
        folder.mkdir()
        source = PANELS[tag][0]
        caps = {k: [1] for k in HISTORY_GRID}
        unit = "é" if source == "code" else "a"
        raw, corpus = ordinary_panel(folder, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        templates[tag] = [json.loads(line) for line in raw.read_text().splitlines()]
        panels[tag] = Panel(corpus, templates[tag][0]["dataset_hash"])

    def save(size, window, label, pilot, shifts):
        endpoints = []
        for t in window:
            direct = label == "dir" and size == "d2048" and t > 128
            path = _checkpoint(f"grug/{DIRECT_END if direct else pilot}", DIRECT_65K[size][1] + t)
            changed = changed_digest and direct and t == 256 and window == LAST
            endpoints.append(Endpoint(path, "different" if changed else f"hash{t}", "master_params"))
        mean = TemporalMean(tuple(endpoints)).metadata()
        for tag, items in templates.items():
            path = root / f"cg169-{tag}-{size}-262x16{label}mean-u{window[-1]}-a.jsonl"
            with path.open("w") as stream:
                for item in reversed(items) if label != "dir" else items:
                    # The terminal reference is deliberately different from each donor.
                    loss = 0.72 if window == LAST else 0.80 + list(WINDOWS).index(size) / 100
                    if item["condition"] == "64k":
                        loss += 0.03
                    if item["condition"] == "full" and item["source"] == "code":
                        loss += shifts[0 if item["uid"] == "a" else 1]
                    row = dict(
                        item,
                        **mean,
                        size=size,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1,
                        bits=loss * item["n_bytes"],
                    )
                    del row["token_bits"]
                    stream.write(json.dumps(row) + "\n")

    save("d2048", LAST, "dir", DIRECT_END, (0, 0))
    for i, (size, window) in enumerate(WINDOWS.items()):
        shifts = (0.0008 + 0.0002 * i, 0.0001) if common is None else (common, common)
        save(size, window, "dir", PILOTS[size], (0, 0))
        save(size, window, "longthree", LONG_CUT_PILOTS[size], shifts)
        if half is not None:
            save(size, window, "halfcut4", HALF_CUT_PILOTS[size], (half, half))

    def treatment(period, shifts):
        save("d2048", LAST, f"terminalcut{period}", TERMINAL_CUT_PILOTS[period], shifts)

    return panels, treatment


def test_independent_panel_probability_locks_period_before_optional_exclusion_or_verification(tmp_path):
    panels, treatment = _archive(tmp_path)
    prior = fit(tmp_path, panels)
    assert prior.selected == 9 and not prior.exploratory
    assert prior.verification is None and 4 not in prior.candidates
    candidate = prior.candidates[5]
    assert candidate.cuts == 367 and candidate.removed_pair_ratio == 367 / 459
    primary = candidate.forecast["primary"]
    assert primary.worst_penalty == pytest.approx(0.00035 * 367 / 459)
    # Both panels have a 1/4 chance of sampling two copies of project a.
    # Multiplying the two fractions preserves independence despite shared RNG seeds.
    panel_pass = primary.panels["cross"].minus_full.noninferior["both_sources"].pass_fraction
    assert panel_pass == pytest.approx(0.75, abs=0.025)
    assert primary.joint_probability == pytest.approx(panel_pass**2)
    assert not candidate.qualified
    for method, delta in (("primary", 0.00035), ("last", 0.000425), ("smaller", 0.000325), ("zero", 0)):
        cross = candidate.forecast[method].panels["cross"]
        assert cross.levels["code"]["full"].value == pytest.approx(0.72 + delta * 367 / 459)
        assert cross.minus_full.delta["book_code"]["G64"].value == pytest.approx(-delta * 367 / 459 / 2)

    skip = overlap_digest(panels["project262"].sha256, "a")
    frozen = fit(tmp_path, panels, exclude_overlap=skip)
    assert frozen.selected == prior.selected
    assert frozen.candidates[5].forecast["primary"].excluded_joint_probability == pytest.approx(panel_pass)
    ratio = 262 / 459
    treatment(7, (ratio * 0.0011, ratio * 0.0001))
    checked = fit(tmp_path, panels, exclude_overlap=skip, verify=7)
    assert checked.candidates == frozen.candidates and checked.selected == 9
    observed = checked.verification
    assert observed is not None and observed.period == 7
    assert observed.actual.passed and observed.actual.joint_probability == pytest.approx(panel_pass**2)
    assert observed.errors["cross_excluded"]["code"]["primary"].max_error.high < 1e-14
    assert observed.errors["cross"]["book_code"]["primary"].max_error.high < 1e-14
    assert observed.errors["fresh"]["code"]["zero"].signed["G64"].value == pytest.approx(ratio * 0.00035)
    json.dumps(asdict(checked), allow_nan=False)


def test_half_uses_measured_effect_and_ties_period_six_on_removed_pairs_only(tmp_path):
    panels, treatment = _archive(tmp_path, common=0.00055, half=0.0003)
    with pytest.raises(ValueError, match="include-half"):
        fit(tmp_path, panels, verify=4)
    treatment(4, (0.0003, 0.0003))
    result = fit(tmp_path, panels, include_half=True, verify=4)
    half, six = result.candidates[4], result.candidates[6]
    assert result.selected == 4 and half.qualified and six.qualified
    assert half.removed_pair_ratio == six.removed_pair_ratio == 2 / 3
    assert half.forecast["primary"].worst_penalty == pytest.approx(0.0003)
    assert result.verification is not None
    assert result.verification.errors["fresh"]["code"]["primary"].max_error.high < 1e-14
    tied = replace(half, forecast=six.forecast)
    assert _select({4: tied, 6: six}) == 6


def test_fallback_is_exploratory_and_wrong_terminal_arm_is_opened_only_by_name(tmp_path):
    panels, treatment = _archive(tmp_path, common=0.0011)
    treatment(9, (0, 0))
    for tag in panels:
        prefix = f"cg169-{tag}-d2048-262x16terminalcut"
        wrong = tmp_path / f"{prefix}10mean-u1833-a.jsonl"
        wrong.write_bytes((tmp_path / f"{prefix}9mean-u1833-a.jsonl").read_bytes())
    result = fit(tmp_path, panels, verify=9)
    assert result.exploratory and result.selected == 10
    assert not any(candidate.qualified for candidate in result.candidates.values())
    assert result.candidates[10].forecast["primary"].joint_probability == 1
    assert result.candidates[8].forecast["primary"].joint_probability == 0
    with pytest.raises(ValueError, match="four-save window"):
        fit(tmp_path, panels, verify=10)


def test_shared_direct_checkpoint_must_have_the_same_digest_in_both_means(tmp_path):
    panels, _ = _archive(tmp_path, changed_digest=True)
    with pytest.raises(ValueError, match="Changed checkpoint"):
        fit(tmp_path, panels)
