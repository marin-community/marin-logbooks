# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict

import pytest

from .direct_262 import DIRECT_END, PILOTS, STAGED_END
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .mean_horizon import fit
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K, PUBLISHED_PREFIX

SAVES = {
    "d768": (16, 32, 64, 95),
    "d1024": (32, 64, 128, 254),
    "d1536": (128, 256, 512, 754),
    "d2048": (256, 512, 1024, 1833),
}


@pytest.fixture
def archive(tmp_path):
    panels, templates = {}, {}
    for tag in GROUPS["cross"]:
        directory = tmp_path / tag
        directory.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {cap: [1] for cap in HISTORY_GRID}
        path, corpus = ordinary_panel(directory, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            del row["token_bits"]
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])
        templates[tag] = rows

    def save(size, *, donor=False, verify=False, surprise=0.0, mixed=False):
        run, start = DIRECT_65K[size]
        pilot = DIRECT_END if size == "d2048" else PILOTS[size]
        parent = f"{PUBLISHED_PREFIX}/{run}/2026.12.23/checkpoints/step-{start}"
        output = {}
        for tag, rows in templates.items():
            code = PANELS[tag][0] == "code"
            prefix = f"{PUBLISHED_PREFIX}/grug/{pilot}/2026.12.23/checkpoints/step-"
            suffix = "other" if code and mixed else "standard"
            endpoints = tuple(Endpoint(prefix + str(start + t), f"{suffix}-{t}", "master_params") for t in SAVES[size])
            slope = 0.0004 if donor else 0.0008
            variants = {}
            if not donor:
                variants["65dir"] = ({"checkpoint": parent}, 0.0)
            for i, (t, ep) in enumerate(zip(SAVES[size], endpoints, strict=True)):
                variants[f"262x16dir-u{t}"] = ({"checkpoint": ep.path}, (i - 3) * slope - 0.0004)
            if donor or verify:
                mean = TemporalMean(endpoints).metadata()
                variants[f"262x16dirmean-u{SAVES[size][-1]}"] = (mean, -1.5 * slope - 0.0004 - 0.0005)
            for label, (identity, shift) in variants.items():
                path = tmp_path / f"cg169-{tag}-{size}-{label}-a.jsonl"
                output[tag] = path
                with path.open("w") as stream:
                    for row in reversed(rows) if "mean" in label else rows:
                        cap = row["condition"]
                        scale = {"4k": 1, "16k": 2, "64k": 3, "full": 4}.get(cap, 1)
                        factor = (3 if code else 1) * (1.3 if row["uid"] == "a" else 0.9)
                        loss = 0.9 + shift * scale * factor
                        if code and cap == "full" and "mean" in label:
                            loss += surprise
                        item = dict(
                            row,
                            **identity,
                            bits=row["n_bytes"] * loss,
                            stage="ctx262k",
                            size=size,
                            qk=1.48,
                            log_scaling_n_floor=16384,
                            log_scaling_alpha=0.2,
                            log_scaling_power=1.0,
                        )
                        stream.write(json.dumps(item) + "\n")
        return output

    return panels, save


@pytest.mark.parametrize(("donor", "recipient"), [("d768", "d1024"), ("d1024", "d1536"), ("d1536", "d2048")])
def test_transfer_pairs_raw_scores_and_mean_across_sources_and_changes_of_reference(tmp_path, archive, donor, recipient):
    panels, save = archive
    save(donor, donor=True)
    save(recipient)
    # Neither a donor parent nor a recipient mean exists yet.
    frozen = fit(tmp_path, panels, recipient)
    assert frozen.actual is None and not frozen.errors
    local = frozen.forecast["local"].minus_last.delta
    assert local["book"]["4k"].value == pytest.approx(-0.0012)
    assert local["code"]["4k"].value == pytest.approx(-0.0036)
    assert frozen.forecast["raw"].minus_last.delta["book"]["4k"].value == pytest.approx(-0.0011)
    # Unit byte-weighted title factor within each source, mean domain factor 2.
    primary = frozen.forecast["transfer"]
    assert primary.minus_last.delta["book_code"]["16k"].value == pytest.approx(-0.0068)
    assert primary.minus_last.delta["book_code"]["G64"].value == pytest.approx(0.0034)
    assert primary.minus_parent.delta["book_code"]["full"].value == pytest.approx(-0.0168)
    save(recipient, verify=True)
    result = fit(tmp_path, panels, recipient, verify=True)
    assert result.forecast == frozen.forecast
    assert result.actual.minus_last.improved["both_sources"].passed
    measured = result.actual.minus_parent.delta["book_code"]["G64"]
    assert measured.value == pytest.approx(0.0042)
    assert measured.low < measured.value < measured.high
    for error in result.errors.values():
        assert error.max_absolute_error["transfer"].high < 1e-12
        assert all(x.high < 0 for x in error.primary_minus_method_max_error.values())
    controls = result.errors["book_code"].local_minus_control_max_error
    assert controls["raw"].value == pytest.approx(-0.0008)
    assert controls["zero"].value == pytest.approx(-0.0096)
    json.dumps(asdict(result), allow_nan=False)


def test_smallest_width_has_no_donor_and_separates_gain_regression_from_loss_improvement(tmp_path, archive):
    panels, save = archive
    save("d768", verify=True, surprise=0.006)
    result = fit(tmp_path, panels, "d768", verify=True)
    assert set(result.forecast) == {"local", "zero"}
    assert result.errors["book"].max_absolute_error["local"].value == pytest.approx(0.002)
    change = result.actual.minus_last
    assert change.delta["code"]["full"].value < 0
    assert change.delta["code"]["G64"].value == pytest.approx(-0.0009)
    assert change.improved["book_code"].passed and not change.noninferior["both_sources"].passed
    assert 0 < change.noninferior["code"].pass_fraction < 1


def test_overlap_applies_to_every_project_arm_only_after_validation(tmp_path, archive):
    panels, save = archive
    save("d768", donor=True)
    path = save("d1024", verify=True)["project262"]
    digest = overlap_digest(panels["project262"].sha256, "b")
    result = fit(tmp_path, panels, "d1024", verify=True, exclude_overlap=digest)
    assert result.actual.minus_last.delta["book_code"]["G64"].value == pytest.approx(0.0017 * (1 + 3 * 1.3) / 2)
    assert result.errors["code"].max_absolute_error["transfer"].high < 1e-12
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows if row["uid"] != "b"))
    with pytest.raises(ValueError, match="Score sets differ"):
        fit(tmp_path, panels, "d1024", verify=True, exclude_overlap=digest)


def test_donor_and_recipient_require_pinned_direct_means_across_sources(tmp_path, archive):
    panels, save = archive
    save("d1536", donor=True, mixed=True)
    path = save("d2048", verify=True)["project262"]
    with pytest.raises(ValueError, match="Different mean manifests"):
        fit(tmp_path, panels, "d2048")
    save("d1536", donor=True)
    original = path.read_text()
    path.write_text(original.replace(DIRECT_END, STAGED_END))
    # Corrupt recipient metadata remains sealed until verification.
    assert fit(tmp_path, panels, "d2048").actual is None
    with pytest.raises(ValueError, match="four-save window"):
        fit(tmp_path, panels, "d2048", verify=True)
    path.write_text(original.replace('"n_tokens": 1', '"n_tokens": 2'))
    with pytest.raises(ValueError, match="token counts"):
        fit(tmp_path, panels, "d2048", verify=True)
    path.write_text(original.replace('"size": "d2048"', '"size": "d2048", "tail_slope": 0.0', 1))
    with pytest.raises(ValueError, match="attention"):
        fit(tmp_path, panels, "d2048", verify=True)
