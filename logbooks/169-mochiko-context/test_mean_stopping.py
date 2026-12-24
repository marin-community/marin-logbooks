# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import pytest

from .direct_262 import BUDGETS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .mean_ladder import MEANS, _paths
from .mean_stopping import fit
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel


@pytest.fixture
def archive(tmp_path):
    panels, templates = {}, {}
    for group in ("cross", "fresh"):
        panels[group] = {}
        for tag in GROUPS[group]:
            folder = tmp_path / tag
            folder.mkdir()
            source = PANELS[tag][0]
            unit = "é" if source == "code" else "x"
            caps = {cap: [1] for cap in HISTORY_GRID}
            path, corpus = ordinary_panel(
                folder, [(source, group + "-a", unit, caps), (source, group + "-b", unit * 3, caps)]
            )
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                del row["token_bits"]
            templates[tag] = rows
            panels[group][tag] = Panel(corpus, rows[0]["dataset_hash"])

    def save(t, *, group="cross", size="d2048", changed=False):
        paths = _paths(size, t)
        sources = tuple(Endpoint(p, "new" if changed and p == paths[-1] else "old", "master_params") for p in paths)
        meta = TemporalMean(sources).metadata()
        for tag in GROUPS[group]:
            path = tmp_path / f"cg169-{tag}-{size}-262x16dirmean-u{t}-a.jsonl"
            code = PANELS[tag][0] == "code"
            with path.open("w") as output:
                for row in templates[tag] if size == "d2048" else reversed(templates[tag]):
                    # The large model is flat until 256, then follows donor loss
                    # changes despite a short loss that is half the donors'.
                    loss = 0.6 if size == "d2048" else 1.2
                    if row["condition"] == "full":
                        age = max(0.0, math.log2(t / 256)) if size == "d2048" else math.log2(t / BUDGETS[size])
                        slope = 0.00025 if code else 0.00005
                        # Byte weights of 1:3 give a pooled multiplier of one.
                        loss -= slope * age * (1.4 if row["uid"].endswith("-a") else 2.6 / 3)
                    if group == "fresh" and code and t == 512 and row["condition"] == "16k":
                        loss += 0.0009
                    score = dict(
                        row,
                        size=size,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1,
                        bits=loss * row["n_bytes"],
                        **meta,
                    )
                    output.write(json.dumps(score) + "\n")

    for size in ("d768", "d1024", "d1536"):
        for t in MEANS[size]:
            save(t, size=size)
    return panels, save


def test_joint_decision_uses_only_the_prefix_and_locks_choices_on_fresh(tmp_path, archive):
    panels, save = archive
    for t in (64, 128, 256):
        save(t)
    args = tmp_path, panels["cross"], 256
    frozen = fit(*args)
    assert frozen.cross is frozen.fresh is None
    assert {m: f.choice.stop for m, f in frozen.forecasts.items()} == {
        "fraction": 512,
        "log": 256,
        "relative": 256,
        "hold": 256,
        "inverse_root": 256,
    }
    primary = frozen.forecasts[frozen.primary]
    assert 0.72 < primary.choice.selection_fraction[512] < 0.78
    assert not primary.stops[256].passed and primary.stops[256].domains["book_code"].passed
    for t in (256, 512, 1024, 1833):
        expected = 0.00025 * math.log2(1833 / t)
        delta = primary.stops[t].domains["code"].difference
        assert delta["full"].value == pytest.approx(expected)
        assert delta["G64"].value == pytest.approx(-expected)
        relative = frozen.forecasts["relative"].stops[t].domains["code"]
        assert relative.difference["full"].value == pytest.approx(expected / 2)

    for t in (512, 1024, 1833):
        save(t)
    verified = fit(*args, verify=True)
    assert verified.forecasts == frozen.forecasts
    assert verified.cross.oracle.stop == 512
    fixed = verified.cross.fixed["fraction"]
    assert fixed.passed and fixed.token_ratio == pytest.approx(1833 / 512)
    assert fixed.pass_fraction == primary.choice.selection_fraction[512]
    assert fixed.reselected_pass_fraction == 1
    assert verified.cross.fixed["hold"].fraction_saved is None

    # Only selected checkpoints and the endpoint are available on fresh.
    for t in (256, 512, 1833):
        save(t, group="fresh")
    fresh = fit(*args, verify=True, fresh=panels["fresh"])
    assert fresh.cross == verified.cross and fresh.forecasts == frozen.forecasts
    assert fresh.fresh.oracle is None and fresh.fresh.fixed["fraction"].reselected_pass_fraction is None
    assert fresh.fresh.fixed["fraction"].stop == 512
    assert not fresh.fresh.fixed["fraction"].passed
    observed = fresh.fresh.observed[512]
    assert observed.domains["book_code"].passed
    assert observed.domains["code"].difference["16k"].value == pytest.approx(0.0009)
    json.dumps(asdict(fresh), allow_nan=False)

    save(1833, group="fresh", changed=True)
    with pytest.raises(ValueError, match="Different four-save means"):
        fit(*args, verify=True, fresh=panels["fresh"])


@pytest.mark.parametrize("origin", [512, 1024])
def test_later_origins_use_exactly_three_means_and_the_rest_of_the_grid(tmp_path, archive, origin):
    panels, save = archive
    prefix = (origin // 4, origin // 2, origin)
    for t in prefix:
        save(t)
    frozen = fit(tmp_path, panels["cross"], origin)
    assert tuple(frozen.checkpoints["d2048"]) == prefix
    expected = (512, 1024, 1833) if origin == 512 else (1024, 1833)
    assert tuple(frozen.forecasts["fraction"].stops) == expected
    assert frozen.forecasts["fraction"].choice.token_ratio == pytest.approx(1833 / origin)
    with pytest.raises(ValueError, match="--verify"):
        fit(tmp_path, panels["cross"], origin, fresh=panels["fresh"])


def test_project_exclusion_changes_the_forecast_and_is_paired_through_verification(tmp_path, archive):
    panels, save = archive
    cross = panels["cross"]
    for t in MEANS["d2048"]:
        save(t)
    skip = overlap_digest(cross["project262"].sha256, "cross-b")
    answer = fit(tmp_path, cross, 256, verify=True, exclude_overlap=skip)
    assert answer.documents["cross"] == {"book": 2, "code": 1}
    assert answer.forecasts["fraction"].choice.stop == answer.cross.oracle.stop == 1024
    assert answer.cross.observed[512].pass_fraction == 0
