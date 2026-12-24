# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .direct_262 import DIRECT_END, PILOTS, STAGED_END
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import ORIGINAL_PANEL
from .matched_exposure import CONTINUATION, DEFAULT
from .mean_262 import fit
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K

EARLY = (8, 16, 32, 64)
MIDDLE = (16, 32, 64, 128)
LAST_1024 = (32, 64, 128, 254)
LAST_1536 = (128, 256, 512, 754)
LAST_2048 = (256, 512, 1024, 1833)


@pytest.fixture
def books(tmp_path):
    caps = {k: [1] for k in ("4k", "64k", "full")}
    path, corpus = ordinary_panel(tmp_path, [("book", "a", "x", caps), ("book", "b", "é!", caps)])
    rows = [json.loads(s) for s in path.read_text().splitlines()]

    def save(arm, steps, *, slope=1, sealed=False, surprise=0.0):
        staged = arm == "staged"
        size = "d2048" if staged else arm
        sources = []
        for step in steps:
            run = PILOTS[size]
            if staged:
                run = DEFAULT if step <= 32 else CONTINUATION if step <= 128 else STAGED_END
            elif size == "d2048" and step > 128:
                run = DIRECT_END
            checkpoint = f"root/grug/{run}/2026.12.23/checkpoints/step-{DIRECT_65K[size][1] + step}"
            sources.append(Endpoint(checkpoint, f"m{step}", "master_params"))
        for i, step in enumerate((*steps, steps[-1])):
            averaged = i == 4
            label = ("ih" if staged else "dir") + ("mean" if averaged else "")
            output = tmp_path / f"cg169-b262-{size}-262x16{label}-u{step}-a.jsonl"
            if averaged and sealed:
                output.write_text("unavailable")
                continue
            metadata = TemporalMean(tuple(sources)).metadata() if averaged else {"checkpoint": sources[i].path}
            with output.open("w") as stream:
                for row in reversed(rows) if i % 2 else rows:
                    n = row["n_bytes"]
                    # Byte pooling gives unit multiplier on the original two books.
                    factor = (1.3 if n == 1 else 0.9) * {"4k": 1, "64k": 2, "full": 4}[row["condition"]]
                    effect = slope * 0.0004 * (-1.5 if averaged else i - 3)
                    if averaged:
                        effect += surprise - 0.0005
                    bits = n * (1 + n * 0.1 + factor * effect)
                    item = dict(
                        row,
                        bits=bits,
                        token_bits=[bits],
                        stage="ctx262k",
                        size=size,
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1.0,
                        **metadata,
                    )
                    stream.write(json.dumps(item) + "\n")
        return output

    return Panel(corpus, rows[0]["dataset_hash"]), save


@pytest.mark.parametrize(
    ("donor", "recipient"),
    [
        (("d768", EARLY), ("d1024", EARLY)),
        (("d768", EARLY), ("d1024", LAST_1024)),
        (("d1024", EARLY), ("d1536", EARLY)),
        (("d1024", EARLY), ("d1536", MIDDLE)),
        (("d1024", LAST_1024), ("d1536", LAST_1536)),
        (("d1536", EARLY), ("d2048", EARLY)),
        (("d1536", MIDDLE), ("d2048", MIDDLE)),
        (("d1536", LAST_1536), ("d2048", LAST_2048)),
        (("d1536", MIDDLE), ("staged", MIDDLE)),
        (("d1536", LAST_1536), ("staged", LAST_2048)),
    ],
)
def test_forecasts_from_raw_drift_and_donor_residual_pair_across_books_and_caps(tmp_path, books, donor, recipient):
    panel, save = books
    save(*donor)
    save(*recipient, slope=2, sealed=True)
    args = tmp_path, panel, recipient[0], recipient[1][-1]
    blind = fit(*args)
    assert blind.actual is None and not blind.error
    assert blind.forecast["local"]["4k"] == pytest.approx(-0.0012)
    assert blind.forecast["raw"]["64k"] == pytest.approx(-0.0022)
    assert blind.forecast["transfer"] == pytest.approx(
        {"4k": -0.0017, "64k": -0.0034, "full": -0.0068, "G4": 0.0051, "G64": 0.0034}
    )
    save(*recipient, slope=2)
    checked = fit(*args, verify=True)
    assert checked.forecast == blind.forecast
    assert checked.actual is not None
    assert checked.actual["G64"].low < checked.actual["G64"].high
    assert checked.max_absolute_error["transfer"].high < 1e-12
    for control in ("raw", "local", "zero"):
        assert checked.transfer_minus_method_max_error[control].high < 0


def test_surprise_has_opposite_error_sign_on_gain_and_full_bpb(tmp_path, books):
    panel, save = books
    save("d768", EARLY)
    save("d1024", EARLY, surprise=0.001)
    result = fit(tmp_path, panel, "d1024", 64, verify=True)
    assert result.error["transfer"]["full"].value == pytest.approx(-0.004)
    assert result.error["transfer"]["G64"].value == pytest.approx(0.002)
    assert result.max_absolute_error["transfer"].value == pytest.approx(0.004)


def test_calibration_has_no_donor_and_rejects_consistent_scores_on_an_unregistered_corpus(tmp_path, books):
    panel, save = books
    save("d768", EARLY)
    result = fit(tmp_path, panel, "d768", 64, verify=True)
    assert set(result.forecast) == {"zero", "local"}
    assert result.error["local"]["64k"].value == pytest.approx(0.001)
    with pytest.raises(ValueError, match="panel"):
        fit(tmp_path, Panel(panel.corpus, ORIGINAL_PANEL), "d768", 64)


def test_staged_recipient_rejects_direct_mean_at_identical_absolute_steps(tmp_path, books):
    panel, save = books
    save("d1536", MIDDLE)
    staged = save("staged", MIDDLE)
    staged.write_bytes(save("d2048", MIDDLE).read_bytes())
    with pytest.raises(ValueError, match="four-save window"):
        fit(tmp_path, panel, "staged", 128, verify=True)


@pytest.mark.parametrize("branch", ["d2048", "staged"])
@pytest.mark.parametrize("window", [(32, 64, 128, 256), (64, 128, 256, 512), (128, 256, 512, 1024)])
def test_rolling_transfer_needs_only_the_same_branch_through_128(tmp_path, books, branch, window):
    panel, save = books
    save(branch, MIDDLE)
    args = tmp_path, panel, branch, window[-1]
    blind = fit(*args)
    assert blind.donor == (branch, 128) and blind.updates == window and blind.actual is None
    assert blind.forecast["transfer"] == pytest.approx(
        {"4k": -0.0011, "64k": -0.0022, "full": -0.0044, "G4": 0.0033, "G64": 0.0022}
    )
    endpoint = save(branch, window, slope=2)
    save(branch, MIDDLE)  # The synthetic writer also touches shared raw files.
    checked = fit(*args, verify=True)
    assert checked.forecast == blind.forecast
    assert checked.error["transfer"]["full"].value == pytest.approx(0.0024)
    assert checked.transfer_minus_method_max_error["zero"].high < 0
    other = "d2048" if branch == "staged" else "staged"
    endpoint.write_bytes(save(other, window).read_bytes())
    with pytest.raises(ValueError, match="four-save window"):
        fit(*args, verify=True)


def test_direct_long_mean_requires_direct_raw_saves_and_the_same_four_manifest_paths(tmp_path, books):
    panel, save = books
    save("d1536", LAST_1536)
    direct = save("d2048", LAST_2048)
    direct.write_bytes(save("staged", LAST_2048).read_bytes())
    with pytest.raises(ValueError, match="four-save window"):
        fit(tmp_path, panel, "d2048", 1833, verify=True)
    raw = tmp_path / "cg169-b262-d2048-262x16dir-u512-a.jsonl"
    raw.write_bytes((tmp_path / "cg169-b262-d2048-262x16ih-u512-a.jsonl").read_bytes())
    with pytest.raises(ValueError, match="262K pilot"):
        fit(tmp_path, panel, "d2048", 1833)


def test_blind_forecast_rejects_mixed_donor_provenance_and_changed_raw_tokenization(tmp_path, books):
    panel, save = books
    path = save("d768", EARLY)
    save("d1024", EARLY, sealed=True)
    original = path.read_text()
    rows = original.splitlines()
    rows[-1] = rows[-1].replace("m64", "other")
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="Inconsistent temporal_mean"):
        fit(tmp_path, panel, "d1024", 64)
    path.write_text(original)
    raw = tmp_path / "cg169-b262-d1024-262x16dir-u32-a.jsonl"
    raw.write_text(raw.read_text().replace('"n_tokens": 1', '"n_tokens": 2'))
    with pytest.raises(ValueError, match="token count"):
        fit(tmp_path, panel, "d1024", 64)
