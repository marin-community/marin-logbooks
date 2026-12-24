# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .direct_262 import PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .pool_audit import overlap_digest
from .pool_effect import fit
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import POOL_PILOTS, TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K


def _panel(root, group):
    panels, rows = {}, {}
    for tag in GROUPS[group]:
        source = PANELS[tag][0]
        scale = 3 if source == "code" else 1
        directory = root / tag
        directory.mkdir()
        caps = {k: [1] for k in (DEFAULT_CAPS if tag == "b262" else HISTORY_GRID)}
        docs = [(source, "a", "x" * scale, caps), (source, "b", "éx" * scale, caps)]
        raw, corpus = ordinary_panel(directory, docs)
        rows[tag] = [json.loads(s) for s in raw.read_text().splitlines()]
        panels[tag] = Panel(corpus, rows[tag][0]["dataset_hash"])

    def write(size, effect, *, n_tokens=1, different_manifests=False):
        start = DIRECT_65K[size][1]
        for tag, data in rows.items():
            book = PANELS[tag][0] == "book"
            for label, pilot in (("dir", PILOTS[size]), ("pool", POOL_PILOTS[size])):
                digest = tag if different_manifests and label == "pool" else pilot
                donors = tuple(
                    Endpoint(_checkpoint(f"grug/{pilot}", start + t), digest, "master_params") for t in (8, 16, 32, 64)
                )
                methods = {"": {"checkpoint": donors[-1].path}, "mean": TemporalMean(donors).metadata()}
                for suffix, identity in methods.items():
                    path = root / f"cg169-{tag}-{size}-262x16{label}{suffix}-u64-a.jsonl"
                    with path.open("w") as stream:
                        for row in reversed(data) if label == "pool" else data:
                            # The same width-independent noise reverses document ranks across sources.
                            noise = (0.0003 if row["uid"] == "a" else -0.0001) * (1 if book else -1)
                            delta = {
                                "4k": 0.00002,
                                "16k": 0.00005,
                                "32k": 0.00007,
                                "64k": -0.0001,
                                "128k": -0.0002,
                                "full": -0.0005 + noise,
                            }
                            bpb = 0.8 if row["uid"] == "a" else 0.4
                            if label == "pool":
                                bpb += delta[row["condition"]] * effect * (1 if book else 3) * (0.5 if suffix else 1)
                            item = dict(
                                row,
                                bits=bpb * row["n_bytes"],
                                n_tokens=n_tokens,
                                size=size,
                                stage="ctx262k",
                                qk=1.48,
                                log_scaling_n_floor=16384,
                                log_scaling_alpha=0.2,
                                log_scaling_power=1.0,
                                **identity,
                            )
                            del item["token_bits"]
                            stream.write(json.dumps(item) + "\n")

    return panels, write


def test_first_pilot_can_measure_raw_and_mean_without_any_donors(tmp_path):
    panels, write = _panel(tmp_path, "b262")
    write("d768", 1)
    result = fit(tmp_path, panels, "d768", {"d768": 0.02}, mean=True, verify=True)
    raw = result.outcomes["book"]["raw"]
    assert not raw.prediction and not raw.error
    assert {k: v.value for k, v in raw.actual.items()} == pytest.approx(
        {"4k": 0.00002, "64k": -0.0001, "full": -0.0005, "G4": 0.00052, "G64": 0.0004}
    )
    assert raw.joint["actual"].pass_fraction == 1
    assert result.outcomes["book"]["mean"].actual["G4"].value == pytest.approx(0.00026)


def test_scale_each_donor_before_averaging_and_reuse_draws_for_recipient_errors(tmp_path):
    panels, write = _panel(tmp_path, "cross")
    write("d768", 1)
    write("d1024", 4)
    args = tmp_path, panels, "d1536", {"d768": 0.02, "d1024": 0.04, "d1536": 0.06}
    donors = ("d768", "d1024")
    locked = fit(*args, donors=donors, mean=True)
    assert set(locked.checkpoints) == set(donors)
    raw = locked.outcomes["book_code"]["raw"]
    assert raw.actual is None and not raw.error
    # Mean of 1 * 3 and 4 * 1.5, with independent source draws and equal weight.
    primary = raw.prediction["primary"]["full"]
    assert (primary.low, primary.value, primary.high) == pytest.approx((-0.00675, -0.0045, -0.00315))
    assert raw.prediction["constant"]["full"].value == pytest.approx(-0.0025)

    write("d1536", 4.5)
    checked = fit(*args, donors=donors, mean=True, verify=True)
    for source, scale in (("book", 1), ("book_code", 2), ("code", 3)):
        for method, factor in (("raw", scale), ("mean", scale * 0.5)):
            result = checked.outcomes[source][method]
            assert result.prediction == locked.outcomes[source][method].prediction
            assert result.actual["G64"].value == pytest.approx(0.0004 * 4.5 * factor)
            assert result.error["constant"]["full"].value == pytest.approx(0.001 * factor)
            assert result.max_absolute_error["primary"].high < 1e-14
            assert result.advantage_over_constant.value == pytest.approx(0.00052 * 2 * factor)
            assert result.advantage_over_zero.value == pytest.approx(0.00052 * 4.5 * factor)
            # The 16K cost violates the guard only in the code endpoint.
            assert result.joint["actual"].passed == (factor != 3)


def test_exclude_audited_code_after_validation_and_keep_the_book_with_the_same_id(tmp_path):
    panels, write = _panel(tmp_path, "cross")
    write("d1024", 1)
    write("d1536", 2)
    result = fit(
        tmp_path,
        panels,
        "d1536",
        {"d1024": 0.05, "d1536": 0.10},
        donors=("d1024",),
        exclude_overlap=overlap_digest(panels["project262"].sha256, "a"),
        verify=True,
    )
    assert result.documents == {"book": 2, "code": 1}
    assert result.outcomes["book"]["raw"].actual["full"].value == pytest.approx(-0.001)
    assert result.outcomes["code"]["raw"].actual["full"].value == pytest.approx(-0.0024)
    assert result.outcomes["book_code"]["raw"].prediction["primary"]["full"].value == pytest.approx(-0.0017)


def test_cross_source_pool_manifest_change_is_rejected_only_when_mean_requested(tmp_path):
    panels, write = _panel(tmp_path, "cross")
    write("d768", 1)
    write("d2048", 2, different_manifests=True)
    args = tmp_path, panels, "d2048", {"d768": 0.02, "d2048": 0.04}
    donors = ("d768",)
    locked = fit(*args, donors=donors, mean=True)
    assert locked.outcomes["book"]["mean"].prediction["primary"]["full"].value == pytest.approx(-0.0005)
    raw = fit(*args, donors=donors, verify=True)
    assert raw.outcomes["book_code"]["raw"].max_absolute_error["primary"].high < 1e-14
    with pytest.raises(ValueError, match="manifests across sources"):
        fit(*args, donors=donors, mean=True, verify=True)


def test_match_tokenization_and_prompts_across_widths_and_reject_an_alias_of_the_control(tmp_path):
    panels, write = _panel(tmp_path, "b262")
    write("d768", 1)
    write("d1024", 2, n_tokens=2)
    args = tmp_path, panels, "d1024", {"d768": 0.02, "d1024": 0.04}
    with pytest.raises(ValueError, match="tokenization"):
        fit(*args, donors=("d768",), verify=True)
    write("d1024", 2)
    pool = tmp_path / "cg169-b262-d1024-262x16pool-u64-a.jsonl"
    rows = [json.loads(line) for line in pool.read_text().splitlines()]
    rows[-1]["prompt_hash"] = "other"
    pool.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        fit(*args, donors=("d768",), verify=True)
    pool.write_bytes((tmp_path / "cg169-b262-d1024-262x16dir-u64-a.jsonl").read_bytes())
    with pytest.raises(ValueError, match="Unexpected model"):
        fit(*args, donors=("d768",), verify=True)


def test_reject_self_forecasting_and_undefined_exposure_ratios_before_reading_any_trial(tmp_path):
    panels, _ = _panel(tmp_path, "b262")
    with pytest.raises(ValueError, match="smaller"):
        fit(tmp_path, panels, "d1024", {"d1024": 0.02}, donors=("d1024",))
    with pytest.raises(ValueError, match="fractional exposure"):
        fit(tmp_path, panels, "d1024", {"d768": 0, "d1024": 0.02}, donors=("d768",))
