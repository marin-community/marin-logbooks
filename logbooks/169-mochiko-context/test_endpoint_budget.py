# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict

import pytest

from .direct_transfer import Panel
from .endpoint_budget import fit
from .handoff_mean import HandoffMean, Scope
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .recipe_262 import _save
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K

WINDOWS = {512: (64, 128, 256, 512), 1024: (128, 256, 512, 1024), 1833: (256, 512, 1024, 1833)}


def _archive(root, group="cross"):
    parent = Endpoint(_checkpoint(*DIRECT_65K["d2048"]), "parent", "master_params")
    panels, templates = {}, {}
    for tag in GROUPS[group]:
        directory = root / tag
        directory.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {c: [1] for c in HISTORY_GRID}
        raw, corpus = ordinary_panel(directory, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(s) for s in raw.read_text().splitlines()]
        for row in rows:
            del row["token_bits"]
        templates[tag] = rows
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])

    def save(t, arm="ihmean", *, shock=0.0, shift64=0.0, replaced=None):
        metadata = {"checkpoint": parent.path}
        if t:
            branch = "staged" if arm == "ihmean" else "direct"
            mean = TemporalMean(
                tuple(
                    Endpoint(_save(branch, step), "changed" if step == replaced else str(step), "master_params")
                    for step in WINDOWS[t]
                )
            )
            metadata = HandoffMean(parent, mean, Scope.BOOST_GLOBAL).metadata() if arm == "haboost" else mean.metadata()
        suffix = f"262x16{arm}-u{t}" if t else "65dir"
        for tag, rows in templates.items():
            path = root / f"cg169-{tag}-d2048-{suffix}-a.jsonl"
            with path.open("w") as stream:
                for row in reversed(rows) if arm == "ihmean" else rows:
                    code, first = row["source"] == "code", row["uid"] == "a"
                    base = 0.9 if first else 0.6
                    delta = {}
                    if t:
                        gain = {512: 0.0008, 1024: 0.0013, 1833: 0.0015}[t] * (1 if first else 1.4)
                        delta = {"16k": 0.0002, "64k": shift64, "full": -gain + shock}
                        if arm == "haboost":
                            delta["full"] -= 0.00036
                            if code:
                                delta["16k"] += 0.00042
                        if arm == "ihmean":
                            delta["full"] += 0.00016 if code else 0.00008
                    record = dict(
                        row,
                        size="d2048",
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1,
                        bits=(base + delta.get(row["condition"], 0)) * row["n_bytes"],
                        **metadata,
                    )
                    stream.write(json.dumps(record) + "\n")

    save(0)
    for t in WINDOWS:
        save(t, "dirmean")
        save(t, "haboost")
    save(512)
    return panels, save


def test_frozen_transfer_only_opens_requested_staged_target(tmp_path):
    panels, save = _archive(tmp_path, "fresh")
    frozen = fit(tmp_path, panels)
    assert not frozen.verification
    assert frozen.earliest == {"direct": 1024, "boost": None, "staged": 1024}
    assert frozen.forecast[1024].worst_penalty["both_sources"].value == pytest.approx(0.00042)
    assert frozen.forecast[1833].minus_terminal["book_code"]["G64"].value == pytest.approx(-0.00012)
    # No u1024 file. The forecast, decision and measured grid stay frozen when u1833 arrives.
    save(1833, shock=0.0006)
    verified = fit(tmp_path, panels, verify=(1833,))
    assert frozen.forecast == verified.forecast
    assert frozen.measured == verified.measured
    assert frozen.earliest == verified.earliest
    assert not verified.verification[1833].joint["both_sources"].passed
    assert verified.verification[1833].parent_guard["both_sources"].passed
    error = verified.forecast_error[1833]["book_code"]
    assert error["full"].value == pytest.approx(-0.0006)
    assert (error["G64"].low, error["G64"].high) == pytest.approx((0.0006, 0.0006))
    json.dumps(asdict(verified), allow_nan=False)


def test_endpoint_and_handoff_guards_must_both_pass_in_each_source(tmp_path):
    panels, save = _archive(tmp_path)
    save(1024, shift64=-0.00065)
    result = fit(tmp_path, panels, 1024)
    # Boost passes endpoint and pooled handoff, but code 16K costs .00062 relative to the parent.
    boost = result.measured["boost"][1024]
    assert boost.noninferior["both_sources"].passed
    assert boost.joint["book_code"].passed
    assert not boost.joint["both_sources"].passed
    assert boost.parent_guard["code"].pass_fraction == 0
    # Only draws containing two copies of 'a' pass book endpoint at boosted u512.
    short = result.measured["boost"][512]
    assert 0.22 < short.noninferior["book"].pass_fraction < 0.28
    assert short.worst_penalty["book"].value == pytest.approx(0.00055)
    # Lower 64K loss alone raises the cost in G64 on the later-origin projection.
    assert set(result.forecast) == {1833}
    staged = result.forecast[1833]
    assert staged.worst_penalty["both_sources"].value == pytest.approx(0.00081)
    assert not staged.noninferior["book"].passed
    with pytest.raises(ValueError, match="later verification"):
        fit(tmp_path, panels, 1024, verify=(1024,))


def test_parent_requires_both_material_full_improvement_and_positive_gain(tmp_path):
    panels, save = _archive(tmp_path)
    save(1024, shock=0.0012)
    save(1833, shift64=-0.00185)
    short, long = fit(tmp_path, panels, verify=(1024, 1833)).verification.values()
    assert short.minus_parent["code"]["G64"].value == pytest.approx(0.00033)
    assert not short.parent_guard["code"].passed
    assert long.minus_parent["code"]["full"].value == pytest.approx(-0.00179)
    assert long.parent_guard["book"].passed
    assert not long.parent_guard["both_sources"].passed


def test_excluded_project_is_validated_before_any_reduction(tmp_path):
    panels, save = _archive(tmp_path)
    skip = overlap_digest(panels["project262"].sha256, "a")
    save(1024)
    result = fit(tmp_path, panels, verify=(1024,), exclude_overlap=skip)
    assert result.documents == {"book": 2, "code": 1}
    assert result.verification[1024].minus_parent["code"]["G64"].value == pytest.approx(0.00166)
    path = tmp_path / "cg169-project262-d2048-262x16ihmean-u1024-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["uid"] == "a":
            row["prompt_hash"] = "wrong"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        fit(tmp_path, panels, verify=(1024,), exclude_overlap=skip)


def test_mixing_mean_manifests_is_rejected_even_at_the_right_steps(tmp_path):
    panels, save = _archive(tmp_path)
    save(1833, replaced=512)
    with pytest.raises(ValueError, match="overlapping means"):
        fit(tmp_path, panels, verify=(1833,))
    save(1024, "haboost", replaced=1024)
    with pytest.raises(ValueError, match="scored uniform mean"):
        fit(tmp_path, panels)
