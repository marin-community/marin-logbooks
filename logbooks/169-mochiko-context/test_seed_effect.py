# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict

import pytest

from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .repeat_pilots import repeat_pilot
from .seed_effect import compare
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K


def _panel(root, group):
    panels, templates = {}, {}
    for tag in GROUPS[group]:
        source = PANELS[tag][0]
        unit = "é" if source == "code" else "x"
        caps = {cap: [1] for cap in HISTORY_GRID}
        directory = root / tag
        directory.mkdir()
        path, corpus = ordinary_panel(directory, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            del row["token_bits"]
        templates[tag] = rows
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])

    def save(size, seed, shift):
        start = DIRECT_65K[size][1]
        suffix = "" if seed == 262144 else f"s{seed}"
        for arm, label in (("full", "dir"), ("cut", "chunk")):
            pilot = repeat_pilot(size, seed, arm)
            sources = tuple(
                Endpoint(_checkpoint(f"grug/{pilot}", start + t), pilot, "master_params") for t in (8, 16, 32, 64)
            )
            for method, identity in (("", {"checkpoint": sources[-1].path}), ("mean", TemporalMean(sources).metadata())):
                for tag, examples in templates.items():
                    path = root / f"cg169-{tag}-{size}-262x16{label}{suffix}{method}-u64-a.jsonl"
                    with path.open("w") as stream:
                        for row in reversed(examples) if arm == "cut" else examples:
                            gain = shift + 4 * (row["uid"] == "a") + 2 * (row["source"] == "code")
                            changes = {"4k": shift - 3.5, "16k": -0.25, "64k": 0.25, "full": 0.25 - gain}
                            bpb = 0.8 + 0.02 * (seed - 262144)
                            if arm == "full":
                                bpb += changes.get(row["condition"], 10) * (0.001 if method else 0.0005)
                            record = dict(
                                row,
                                bits=bpb * row["n_bytes"],
                                size=size,
                                stage="ctx262k",
                                qk=1.48,
                                log_scaling_n_floor=16384,
                                log_scaling_alpha=0.2,
                                log_scaling_power=1.0,
                                **identity,
                            )
                            stream.write(json.dumps(record) + "\n")

    for size, shift in (("d768", 0), ("d1024", 1), ("d1536", 5), ("d2048", 2)):
        save(size, 262144, shift)
    return panels, save


def test_recipient_only_verification_preserves_original_forecast_and_pairs_documents(tmp_path):
    panels, save = _panel(tmp_path, "fresh")
    frozen = compare(tmp_path, panels, "d1536").outcomes["book_code"]["mean"]
    assert frozen.effect is None and not frozen.error
    # Pool 1:3 within each domain, then weight both domains equally despite twice as many code bytes.
    assert {k: x["G64"].value for k, x in frozen.prediction.items()} == pytest.approx(
        {"own": 0.007, "others": 0.003, "shrink": 0.005}
    )
    save("d1536", 262145, 2)
    save("d1536", 262146, 4)
    result = compare(tmp_path, panels, "d1536", verify=True)
    pooled = result.outcomes["book_code"]["mean"]
    assert pooled.prediction == frozen.prediction
    assert pooled.effect is not None
    assert pooled.effect.mean["G64"].value == pytest.approx(0.017 / 3)
    assert pooled.effect.seed_sd["G64"] == pytest.approx(0.001 * (7 / 3) ** 0.5)
    assert pooled.effect.repeat_mean["full"].value == pytest.approx(-0.00475)
    repeats = pooled.effect.repeat_mean["G64"]
    assert (repeats.low, repeats.value, repeats.high) == pytest.approx((0.004, 0.005, 0.008))
    assert pooled.error["own"]["G64"].low == pytest.approx(0.002)
    assert pooled.error["others"]["G64"].high == pytest.approx(-0.002)
    assert pooled.max_absolute_error["shrink"].high < 1e-14
    assert not pooled.sign_agreement["own"]["4k"] and pooled.sign_agreement["others"]["4k"]
    assert pooled.width_minus_others is not None and pooled.width_minus_others.both_retain_sign["G64"]
    assert result.outcomes["book"]["mean"].effect.repeat_mean["G64"].value == pytest.approx(0.004)
    assert result.outcomes["code"]["raw"].effect.repeat_mean["G64"].value == pytest.approx(0.003)
    json.dumps(asdict(result), allow_nan=False)


def test_same_seed_width_contrast_can_reverse_despite_positive_effect_on_every_seed(tmp_path):
    panels, save = _panel(tmp_path, "cross")
    for size, first, second in (("d768", 3, 1), ("d1024", 4, 2), ("d1536", 2, 4), ("d2048", 5, 3)):
        save(size, 262145, first)
        save(size, 262146, second)
    skip = overlap_digest(panels["project262"].sha256, "a")
    args = tmp_path, panels, "d1536"
    frozen = compare(*args, exclude_overlap=skip)
    result = compare(*args, verify=True, paired_widths=True, exclude_overlap=skip)
    assert result.documents == {"book": 2, "code": 1}
    pooled = result.outcomes["book_code"]["mean"]
    assert pooled.prediction == frozen.outcomes["book_code"]["mean"].prediction
    assert pooled.effect is not None and pooled.effect.both_retain_sign["G64"]
    assert pooled.effect.repeat_mean["G64"].value == pytest.approx(0.0045)
    excess = pooled.width_minus_others
    assert excess is not None and not excess.both_retain_sign["G64"]
    assert {s: x["G64"].value for s, x in excess.by_seed.items()} == pytest.approx(
        {262144: 0.004, 262145: -0.002, 262146: 0.002}
    )
    assert excess.repeat_mean["G64"].low == pytest.approx(0)
    assert excess.repeat_mean["G64"].high == pytest.approx(0)
    assert excess.repeat_minus_original["G64"].value == pytest.approx(-0.004)


def test_repeat_seed_splice_is_invisible_to_forecast_and_rejected_on_verification(tmp_path):
    panels, save = _panel(tmp_path, "cross")
    save("d768", 262145, 2)
    save("d768", 262146, 4)
    path = tmp_path / "cg169-project262-d768-262x16chunks262146mean-u64-a.jsonl"
    path.write_bytes(path.with_name(path.name.replace("262146", "262145")).read_bytes())
    args = tmp_path, panels, "d768"
    assert compare(*args).outcomes["code"]["mean"].effect is None
    with pytest.raises(ValueError, match="--verify"):
        compare(*args, paired_widths=True)
    with pytest.raises(ValueError, match="four-save window"):
        compare(*args, verify=True)
