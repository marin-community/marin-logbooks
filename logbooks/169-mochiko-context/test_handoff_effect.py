# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict, replace

import pytest

from .direct_262 import DIRECT_END, PILOTS
from .direct_transfer import Panel
from .handoff_effect import compare
from .handoff_mean import HandoffMean, Scope
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K


def _archive(root, group, size, window):
    target = window[-1]
    name, start = DIRECT_65K[size]
    parent = Endpoint(_checkpoint(name, start), "parent", "master_params")
    endpoints = []
    for t in window:
        run = DIRECT_END if size == "d2048" and t >= 256 else PILOTS[size]
        endpoints.append(Endpoint(_checkpoint("grug/" + run, start + t), str(t), "master_params"))
    mean = TemporalMean(tuple(endpoints))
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

    def save(arm, metadata, extra_short=0.0):
        for tag, rows in templates.items():
            suffix = arm if arm == "65dir" else f"262x16{arm}-u{target}"
            path = root / f"cg169-{tag}-{size}-{suffix}-a.jsonl"
            with path.open("w") as stream:
                for row in reversed(rows) if arm == "haglobal" else rows:
                    code = row["source"] == "code"
                    gap = (0.0016 if row["uid"] == "a" else 0.0008) * (2 if code else 1)
                    base = 0.9 if row["uid"] == "a" else 0.6
                    if arm == "65dir":
                        delta = {}
                    elif arm == "dirmean":
                        delta = {"4k": 0.0001, "16k": 0.0004, "64k": -0.0002, "full": -0.0002 - gap}
                    else:
                        gain = {"haall": 0.75, "haglobal": 1.0, "haboost": 1.5}[arm] * gap
                        delta = {"4k": 0.000075, "16k": 0.0003, "64k": -0.00015, "full": -0.00015 - gain}
                        if code:
                            delta["16k"] += extra_short
                    record = dict(
                        row,
                        size=size,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1,
                        bits=(base + delta.get(row["condition"], 0)) * row["n_bytes"],
                        **metadata,
                    )
                    stream.write(json.dumps(record) + "\n")

    save("65dir", {"checkpoint": parent.path})
    save("dirmean", mean.metadata())
    return panels, parent, mean, save


@pytest.mark.parametrize(
    ("group", "size", "window"),
    [
        ("cross", "d768", (16, 32, 64, 95)),
        ("fresh", "d1024", (8, 16, 32, 64)),
        ("cross", "d1536", (128, 256, 512, 754)),
        ("fresh", "d2048", (64, 128, 256, 512)),
        ("cross", "d2048", (128, 256, 512, 1024)),
        ("fresh", "d2048", (256, 512, 1024, 1833)),
    ],
)
def test_blind_forecasts_keep_paired_history_gain_and_charge_mean_cost(tmp_path, group, size, window):
    panels, parent, mean, save = _archive(tmp_path, group, size, window)
    args = tmp_path, panels, size, window[-1]
    frozen = compare(*args)
    pooled = frozen.outcomes["book_code"]["haglobal"]
    assert pooled.actual is None
    # Book and code have .001 and .002 added G64 after byte pooling.
    assert pooled.prediction["quarter"]["G64"].value == pytest.approx(-0.000375)
    assert pooled.prediction["quarter"]["full"].value == pytest.approx(0.000425)
    assert pooled.prediction["preserve"]["full"].value == pytest.approx(0.00005)
    assert pooled.prediction["preserve"]["G64"].value == 0

    save("haall", HandoffMean(parent, mean, Scope.ALL).metadata())
    save("haglobal", HandoffMean(parent, mean, Scope.PRESERVE_GLOBAL).metadata())
    result = compare(*args, verify=True)
    json.dumps(asdict(result), allow_nan=False)
    arms = result.outcomes["book_code"]
    for arm, method in (("haall", "quarter"), ("haglobal", "preserve"), ("haglobal_minus_haall", "preserve")):
        assert arms[arm].prediction == frozen.outcomes["book_code"][arm].prediction
        assert arms[arm].max_absolute_error[method].high < 1e-14
    contrast = arms["haglobal_minus_haall"].actual
    assert contrast is not None
    assert contrast["G64"].value == pytest.approx(0.000375)
    assert contrast["full"].value == pytest.approx(-0.000375)
    assert arms["haglobal"].max_absolute_error["zero"].value == pytest.approx(0.0001)
    # Code alone costs .00055 on full. Joint passes only with two copies of code b.
    all_checks = result.joint["haall"]["actual"]
    assert all_checks["book_code"].passed and not all_checks["both_sources"].passed
    assert all_checks["both_sources"].pass_fraction == pytest.approx(0.25, abs=0.025)
    assert result.joint["haglobal"]["actual"]["both_sources"].pass_fraction == 1


def test_parent_short_limit_and_overlap_removal_apply_to_both_arms(tmp_path):
    panels, parent, mean, save = _archive(tmp_path, "cross", "d1024", (32, 64, 128, 254))
    digest = overlap_digest(panels["project262"].sha256, "a")
    args = tmp_path, panels, "d1024", 254
    save("haall", HandoffMean(parent, mean, Scope.ALL).metadata())
    save("haglobal", HandoffMean(parent, mean, Scope.PRESERVE_GLOBAL).metadata(), extra_short=0.0003)
    result = compare(*args, verify=True, exclude_overlap=digest)
    assert result.documents == {"book": 2, "code": 1}
    assert result.joint["haall"]["actual"]["both_sources"].passed
    assert not result.joint["haglobal"]["actual"]["both_sources"].passed
    path = tmp_path / "cg169-project262-d1024-262x16haall-u254-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["uid"] == "a":
            row["prompt_hash"] = "wrong"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        compare(*args, verify=True, exclude_overlap=digest)


def test_rejects_internally_valid_but_different_anchors_and_swapped_scope(tmp_path):
    panels, parent, mean, save = _archive(tmp_path, "cross", "d2048", (8, 16, 32, 64))
    args = tmp_path, panels, "d2048", 64
    common = HandoffMean(parent, mean, Scope.ALL)
    save("haall", common.metadata())
    save("haglobal", common.metadata())
    with pytest.raises(ValueError, match="scope"):
        compare(*args, verify=True)
    preserved = replace(common, scope=Scope.PRESERVE_GLOBAL)
    save("haglobal", replace(preserved, parent=replace(parent, metadata_digest="changed")).metadata())
    with pytest.raises(ValueError, match="handoff manifests"):
        compare(*args, verify=True)
    changed = TemporalMean((*mean.sources[:-1], replace(mean.sources[-1], metadata_digest="changed")))
    save("haglobal", replace(preserved, mean=changed).metadata())
    with pytest.raises(ValueError, match="scored uniform mean"):
        compare(*args, verify=True)


def test_boost_only_opens_outcomes_on_explicit_verification_and_reuses_paired_draws(tmp_path):
    panels, parent, mean, save = _archive(tmp_path, "cross", "d1536", (128, 256, 512, 754))
    args = tmp_path, panels, "d1536", 754
    digest = overlap_digest(panels["project262"].sha256, "a")
    save("haall", HandoffMean(parent, mean, Scope.ALL).metadata())
    with pytest.raises(FileNotFoundError, match="haglobal"):
        compare(*args, boost=True)
    preserved = HandoffMean(parent, mean, Scope.PRESERVE_GLOBAL)
    save("haglobal", preserved.metadata())
    save("haboost", preserved.metadata())
    assert "haboost" not in compare(*args, verify=True).checkpoints
    frozen = compare(*args, boost=True, exclude_overlap=digest)
    assert frozen.documents == {"book": 2, "code": 1}
    assert set(frozen.outcomes["book_code"]) == {"haboost"}
    forecast = frozen.outcomes["book_code"]["haboost"]
    assert forecast.actual is None
    # Pooled G64 averages .001 from books and .0016 from the retained project.
    assert forecast.prediction["linear"]["G64"].value == pytest.approx(0.00065)
    assert forecast.prediction["linear"]["full"].value == pytest.approx(-0.0006)
    assert forecast.prediction["hold"]["full"].value == pytest.approx(0.00005)
    with pytest.raises(ValueError, match="scope"):
        compare(*args, verify=True, boost=True)

    save("haboost", replace(preserved, scope=Scope.BOOST_GLOBAL).metadata(), extra_short=0.0003)
    checked = compare(*args, boost=True, verify=True, exclude_overlap=digest)
    effect = checked.outcomes["book_code"]["haboost"]
    assert effect.prediction == forecast.prediction
    assert effect.max_absolute_error["linear"].value == pytest.approx(0.00015)
    assert checked.outcomes["book"]["haboost"].max_absolute_error["linear"].high < 1e-14
    assert effect.max_absolute_error["hold"].value == pytest.approx(0.00065)
    assert effect.max_absolute_error["zero"].value == pytest.approx(0.00065)
    checks = checked.joint["haboost"]
    assert checks["linear"]["both_sources"].passed
    assert checks["actual"]["book_code"].passed
    assert not checks["actual"]["both_sources"].passed
