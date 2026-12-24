# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .direct_transfer import Panel
from .history_mrcr import compare
from .history_view import HISTORY_PILOTS
from .interpolate import Endpoint
from .matched_continuation import DIRECT_65K
from .repeat_262 import _checkpoint
from .repeat_pilots import repeat_pilot
from .temporal_mean import TemporalMean
from .testing_corpus import mrcr_scores


def _files(tmp_path, size, seed):
    # The two answer lengths straddle the opening cutoff. Each token covers two bytes.
    cases = [
        (n, start + i, 16 if i % 2 == 0 else 48, 1 + i % 2, 2, 1)
        for n in (2, 4, 8)
        for start in (4096, 65536, 131072)
        for i in range(12)
    ]
    panel, base = mrcr_scores(tmp_path, cases)
    rows = [json.loads(line) for line in base.read_text().splitlines()]
    pilots = {
        "reference": repeat_pilot(size, seed, "full"),
        "near": HISTORY_PILOTS[size, "near"],
        "far": HISTORY_PILOTS[size, "far"],
    }
    paths = {}
    for arm, pilot in pilots.items():
        paths[arm] = path = tmp_path / arm
        sources = tuple(
            Endpoint(_checkpoint(f"grug/{pilot}", DIRECT_65K[size][1] + step), pilot, "master_params")
            for step in (8, 16, 32, 64)
        )
        identity = TemporalMean(sources).metadata()
        with path.open("w") as out:
            for row in reversed(rows) if arm == "far" else rows:
                condition = row["condition"]
                loss = row["bits"] / row["n_bytes"]
                if arm != "reference" and condition == "full":
                    loss -= 0.125
                if arm == "far" and condition == "4k":
                    loss += 0.125
                tokens = [loss] * (row["n_bytes"] // 2)
                if arm == "far" and row["distance"] >= 65536:
                    change = {"full": -0.25, "remove_needle": 0.125}.get(condition, 0.0)
                    tokens[:16] = [x + change for x in tokens[:16]]
                raw = dict(
                    row,
                    **identity,
                    size=size,
                    stage="ctx262k",
                    qk=1.48,
                    log_scaling_n_floor=16384,
                    log_scaling_alpha=0.2,
                    log_scaling_power=1.0,
                    n_tokens=len(tokens),
                    bits=sum(tokens),
                    first_bits=tokens[0],
                    token_bits=tokens,
                )
                out.write(json.dumps(raw) + "\n")
    return Panel(panel, rows[0]["dataset_hash"]), paths


def test_balanced_body_perplexity_and_paired_opening_benefit(tmp_path):
    panel, files = _files(tmp_path, "d1024", 262145)
    result = compare(panel, "d1024", **files)
    group = result.groups["overall"]
    assert (group.conversations, group.target_bytes, group.first16_tokens) == (108, 3456, 1296)
    assert group.estimates["reference"]["ppl_full"].value == pytest.approx(2**1.75)
    assert group.estimates["reference"]["ppl_4k"].value == 16
    assert group.estimates["reference"]["bpb_full"].value == 0.875
    assert group.estimates["reference"]["bpb_full"].low < group.estimates["reference"]["bpb_full"].high
    paired = group.estimates["near_minus_reference"]["bpb_full"]
    assert paired.low == paired.value == paired.high == -0.0625
    assert result.groups["needles=4"].conversations == 36
    assert result.groups["distance=[4096,65536)"].estimates["far_minus_near"]["benefit_bpb"].value == 0
    for name in ("distance=[65536,131072)", "distance=[131072,inf)", "distance>=65536"):
        contrast = result.groups[name].estimates["far_minus_near"]
        assert contrast["bpb_full"].value == -0.09375
        assert contrast["benefit_bpb"].value == 0.140625
        assert contrast["g4"].value == 0.15625
        assert contrast["first16_full_bpt"].value == -0.25
        start = contrast["first16_benefit_bpt"]
        assert start.low == start.high == start.value == 0.375


def test_rejects_original_shuffle_for_the_d1024_repeat(tmp_path):
    panel, files = _files(tmp_path, "d1024", 262144)
    with pytest.raises(ValueError, match="four-save window"):
        compare(panel, "d1024", **files)


@pytest.mark.parametrize("corruption", ["metadata", "token_bits", "prompt_hash"])
def test_rejects_altered_last_row_in_an_otherwise_matched_file(tmp_path, corruption):
    panel, files = _files(tmp_path, "d2048", 262144)
    path = files["far"]
    lines = path.read_text().splitlines()
    row = json.loads(lines[-1])
    if corruption == "metadata":
        row["temporal_sources"][1]["metadata_digest"] = "changed"
    elif corruption == "token_bits":
        row["token_bits"][0] += 0.01
    else:
        row["prompt_hash"] = "different"
    lines[-1] = json.dumps(row)
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match=r"metadata|per-token|evaluation inputs"):
        compare(panel, "d2048", **files)
