# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pytest

from .direct_transfer import PILOTS, Panel, fit
from .testing_policy import ordinary_panel

HANDOFF = {"d768": 11420, "d1024": 30552, "d1536": 90767}


@pytest.fixture
def pilots(tmp_path):
    templates = {}
    panels = []
    for tag, sources in (("p65", ("book", "code")), ("lcrossbooks65", ("book",)), ("lproject65", ("code",))):
        docs = []
        for source in sources:
            # One- and three-byte targets, each with the same number of token scores.
            for i, text in enumerate(("x", "é!")):
                docs.append((source, f"{tag}-{i}", text, {"4k": [1], "16k": [1], "full": [1]}))
        directory = tmp_path / tag
        directory.mkdir()
        raw, corpus = ordinary_panel(directory, docs)
        templates[tag] = [json.loads(line) for line in raw.read_text().splitlines()]
        panels.append(Panel(corpus, templates[tag][0]["dataset_hash"]))

    def write(size, t, *, donor=False):
        paths = {}
        for tag, rows in templates.items():
            path = tmp_path / f"cg169-{tag}-{size}-65x16gd4k-u{t}-a.jsonl"
            paths[tag] = path
            dev = tag == "p65"
            with path.open("w") as out:
                for row in rows:
                    n = row["n_bytes"]
                    book = row["source"] == "book"
                    level = 1 + 0.04 * (n == 3) + 0.1 * (not book) + 0.3 * dev + 0.2 * donor
                    noise = 0.003 if n == 1 else -0.001
                    loss = {"4k": level, "16k": level - 0.02, "full": level - 0.04}
                    if donor and t > 128:
                        loss["4k"] += 0.002
                        loss["16k"] += 0.020
                        loss["full"] += noise - (0.018 if dev else 0.012 if book else 0.004)
                    elif not donor and t <= 128:
                        loss["full"] -= (0.016 if dev else 0.008) * (1 - math.sqrt(128 / t))
                    elif not donor:
                        loss["4k"] += 0.001
                        loss["16k"] -= 0.010
                        loss["full"] += noise - 0.0064
                    row.update(
                        size=size,
                        stage="ctx65k",
                        checkpoint=f"root/grug/{PILOTS[size]}/2026.12.23/checkpoints/step-{HANDOFF[size] + t}",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1.0,
                        bits=n * loss[row["condition"]],
                    )
                    out.write(json.dumps(row) + "\n")
        return paths

    return panels, write


@pytest.mark.parametrize(("donor", "recipient"), [("d768", "d1024"), ("d1024", "d1536")])
def test_frozen_direct_forecasts_only_open_requested_endpoints(tmp_path, pilots, donor, recipient):
    panels, write = pilots
    for t in (128, 256, 512, 768):
        write(donor, t, donor=True)
    for t in (8, 32, 64, 128):
        write(recipient, t)
    for t in (256, 512, 768):
        for path in write(recipient, t).values():
            path.write_text("sealed")

    blind = list(fit(tmp_path, *panels, recipient))
    write(recipient, 512)
    checked = list(fit(tmp_path, *panels, recipient, verify=(512,)))
    assert [row.forecast for row in checked] == [row.forecast for row in blind]
    assert all(row.actual is None for row in blind)
    assert {row.target for row in checked if row.actual is not None} == {512}
    assert {row.target for row in checked} == {256, 512, 768}
    fresh = [row for row in checked if row.target == 512 and row.panel == "fresh"]
    results = {row.method: row for row in fresh if row.domain == "book_code"}
    assert results["hold"].forecast["4k"] == pytest.approx(1.08)
    assert results["inverse_root"].forecast["full"] == pytest.approx(1.036)
    assert results["blend"].forecast == pytest.approx(
        {"4k": 1.081, "16k": 1.07, "full": 1.034, "G4": 0.047, "G16": 0.036}
    )
    assert results["dev_increment"].forecast["full"] == pytest.approx(1.022)
    assert results["dev_donor_blend"].forecast["full"] == pytest.approx(1.029)
    assert results["dev_blend_change"].forecast["full"] == pytest.approx(1.027)

    # The 16K miss is deliberately large and outside the three-coordinate decision rule.
    blend = results["blend"]
    assert blend.error["16k"].value == pytest.approx(0.02)
    assert blend.max_absolute_error == pytest.approx(0.0004)
    assert results["hold"].blend_minus_method_max_error.value == pytest.approx(0.0004 - 0.0074)
    # Same-panel donor and recipient have identical document effects. Identical
    # effects on the development panel must still be resampled independently.
    common = results["increment"].error["full"]
    independent = results["dev_increment"].error["full"]
    assert common.low == pytest.approx(common.high)
    assert independent.high - independent.low > 0.002
    levels = {row.domain: row.forecast["full"] for row in fresh if row.method == "increment"}
    assert levels == pytest.approx({"book": 0.978, "code": 1.086, "book_code": 1.032})


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("-c986e1cf/", "-22222222/", "pilot"),
        ('"log_scaling_n_floor": 16384', '"log_scaling_n_floor": 5632', "attention"),
        ('"n_bytes": 3', '"n_bytes": 4', "corpus"),
        ("step-31064", "step-31065", "Expected update"),
    ],
)
def test_verification_rejects_changed_endpoint_or_target(tmp_path, pilots, old, new, message):
    panels, write = pilots
    for t in (128, 256, 512, 768):
        write("d768", t, donor=True)
    for t in (8, 32, 64, 128):
        write("d1024", t)
    endpoint = write("d1024", 512)["lcrossbooks65"]
    endpoint.write_text(endpoint.read_text().replace(old, new))
    with pytest.raises(ValueError, match=message):
        list(fit(tmp_path, *panels, "d1024", verify=(512,)))
