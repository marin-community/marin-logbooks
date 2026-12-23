# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pytest

from .matched_exposure import CONTINUATION, DEFAULT, DONOR, FAST, QUARTER, REGULAR, contrast, probe, project
from .testing_policy import ordinary_panel
from .train import D2048_65K_NAME


def _exposure(t, *, donor=False, rate=1):
    # Independent reference for the two ladder cooldowns at their actual handoffs.
    offset, duration = (30864, 31618) if donor else (4096, 76908)
    return rate * sum(0.05 - 0.04 * k / duration for k in range(offset, offset + t))


@pytest.fixture
def panel(tmp_path):
    caps = {"4k": [1], "16k": [1], "64k": [1], "full": [1]}
    raw, corpus = ordinary_panel(tmp_path, [("book", "1", "a", caps), ("book", "2", "é!", caps)])

    def save(run, t, *, floor=None):
        small = run in (DONOR, FAST, REGULAR)
        if run in (FAST, REGULAR):
            clock = t * (4 if run == FAST else 1)
            size, start = "d1024", 40941
        else:
            clock = _exposure(t, donor=small, rate=0.25 if run == QUARTER else 1)
            size, start = ("d1536", 121631) if small else ("d2048", 224884)
        z = math.log(clock) if t else 0
        loss = {"4k": 1 + 0.001 * z, "16k": 0.99, "64k": 0.98 - 0.001 * z, "full": 0.96 - 0.008 * z}
        path = tmp_path / f"{run.split('/')[-1]}-u{t}.jsonl"
        with path.open("w") as out:
            for line in raw.read_text().splitlines():
                row = json.loads(line)
                n = row["n_bytes"]
                # Levels differ by donor and title. Only the change transfers.
                row.update(
                    bits=n * (loss[row["condition"]] + 0.2 * small + 0.01 * (n == 3)),
                    checkpoint=f"root/grug/{run.split('/')[-1]}/2026.12.23/checkpoints/step-{start + t}",
                    size=size,
                    stage="ctx262k",
                    qk=1.66 if small else 1.48,
                    log_scaling_n_floor=floor or (65536 if small else 16384),
                    log_scaling_alpha=0.2,
                    log_scaling_power=1.0,
                )
                out.write(json.dumps(row) + "\n")
        return path

    donor = [save(DONOR, t) for t in (32, 64, 128, 256, 512)]
    return corpus, save, donor


@pytest.mark.parametrize("steps", [16, 64])
def test_fast_probe_prices_the_truncated_dose_match(panel, steps):
    corpus, save, _ = panel
    later = min(4 * steps, 254)
    paths = dict(equal_steps=save(REGULAR, steps), equal_dose=save(REGULAR, later))
    blind = probe(corpus, **paths)
    result = probe(corpus, **paths, verify=save(FAST, steps))
    assert blind["dose"] == result["dose"]
    assert result["steps_max_error"]["value"] == pytest.approx(0.009 * math.log(4))
    assert result["dose_max_error"]["value"] == pytest.approx(0.009 * math.log(4 * steps / later))
    assert result["dose_minus_steps_max_error"]["high"] < 0


@pytest.mark.parametrize(
    ("pilot", "end", "target", "rate"), [(DEFAULT, CONTINUATION, 128, 1), (QUARTER, QUARTER, 256, 0.25)]
)
def test_log_rate_transfer_predicts_held_losses_and_gains_without_target_files(panel, pilot, end, target, rate):
    corpus, save, donor = panel
    series = [save(pilot, t) for t in (8, 16, 32)]
    if pilot == DEFAULT:
        with pytest.raises(ValueError, match="outside donor support"):
            project(corpus, series=series, donor=donor, target=target)
        donor.append(save(DONOR, 754))
    blind = project(corpus, series=series, donor=donor, target=target)
    verified = project(corpus, series=series, donor=donor, target=target, verify=save(end, target))
    assert blind["forecast"] == verified["forecast"]
    assert "actual" not in blind
    z = math.log(_exposure(target, rate=rate))
    assert blind["forecast"]["full"]["exposure"]["value"] == pytest.approx(0.9675 - 0.008 * z)
    assert blind["forecast"]["G64"]["exposure"]["value"] == pytest.approx(0.02 + 0.007 * z)
    assert blind["forecast"]["G4"]["exposure"]["value"] == pytest.approx(0.04 + 0.009 * z)
    assert verified["max_absolute_error"]["exposure"]["high"] < 1e-8
    assert verified["exposure_minus_other_max_error"]["steps"]["high"] < 0
    assert verified["exposure_minus_other_max_error"]["hold"]["high"] < 0


def test_matched_contrast_cancels_title_variance_and_checks_parent_short_cost(panel):
    corpus, save, _ = panel
    default = save(CONTINUATION, 64)
    quarter = save(QUARTER, 256)
    result = contrast(corpus, default=default, quarter=quarter, parent=save(D2048_65K_NAME, 0), include_16k=True)
    a, b = _exposure(64), _exposure(256, rate=0.25)
    assert result["default"]["actual"]["full"]["low"] < result["default"]["actual"]["full"]["high"]
    assert result["quarter"]["minus_parent"]["4k"]["value"] == pytest.approx(0.001 * math.log(b))
    assert result["default"]["minus_parent"]["16k"]["value"] == 0
    change = result["default_minus_quarter"]["full"]
    assert [change["low"], change["high"]] == pytest.approx([-0.008 * math.log(a / b)] * 2)
    with pytest.raises(ValueError, match="t and 4t"):
        contrast(corpus, default=default, quarter=save(QUARTER, 128))


def test_registered_step_recipe_and_attention_prevent_crossed_pilots(panel):
    corpus, save, donor = panel
    series = [save(DEFAULT, t) for t in (8, 16, 32)]
    with pytest.raises(ValueError, match="Unverified continuation"):
        project(corpus, series=series, donor=donor, target=64, verify=save(CONTINUATION[:-8] + "23456789", 64))
    with pytest.raises(ValueError, match="Expected update"):
        project(corpus, series=[series[0], series[2], series[1]], donor=donor, target=64)
    wrong = [save(DEFAULT, t, floor=5632) for t in (8, 16, 32)]
    with pytest.raises(ValueError, match="registered attention"):
        project(corpus, series=wrong, donor=donor, target=64)
