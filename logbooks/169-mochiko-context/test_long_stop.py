# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pytest

from .corpus import TOKENIZER_REVISION
from .direct_transfer import Panel
from .long_stop import evaluate
from .long_transfer import EXTENSIONS, PREFIX, TARGETS, _path
from .normalized_transfer import CHILD, RUNS, SAVES
from .testing_policy import ordinary_panel

HANDOFF = {"d768": 11420, "d1024": 30552, "d1536": 90767, "d2048": 220788}


@pytest.fixture
def ledgers(tmp_path):
    panels = []
    templates = {}
    for tag, sources in (("p65", ("book", "code")), ("crossbooks65", ("book",)), ("project65", ("code",))):
        directory = tmp_path / tag
        directory.mkdir()
        docs = [(s, str(i), text, {"4k": [1], "full": [1]}) for s in sources for i, text in enumerate(("x", "é!"))]
        path, corpus = ordinary_panel(directory, docs)
        templates[tag] = [json.loads(line) for line in path.read_text().splitlines()]
        panels.append(Panel(corpus, templates[tag][0]["dataset_hash"]))

    def save(size, t, *, dev=0.0, fresh=0.0, short_cost=0.0):
        name = RUNS[size]
        if size == "d2048" and t > 2048:
            name = CHILD if t <= 4096 else EXTENSIONS[size]
        elif size != "d2048" and t > 768:
            name = EXTENSIONS[size]
        for tag, rows in templates.items():
            path = _path(tmp_path, tag, size, t)
            with path.open("w") as out:
                for row in rows:
                    n = row["n_bytes"]
                    # Per-document offsets cancel on paired draws. The gain
                    # multiplier has byte-pooled mean one within either source.
                    offset = 0.08 if n == 1 else 0.0
                    gain = (dev if tag == "p65" else fresh) * (1.6 if n == 1 else 0.8)
                    bits = n * (1 + offset + (short_cost if row["condition"] == "4k" else -0.04 - gain))
                    item = dict(
                        row,
                        size=size,
                        stage="ctx65k",
                        checkpoint=f"root/grug/{name}/2026.12.23/checkpoints/step-{HANDOFF[size] + t}",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1.0,
                        bits=bits,
                        token_bits=[bits],
                    )
                    if path.name.endswith("-tok.jsonl"):
                        item.update(tokenizer_revision=TOKENIZER_REVISION, conditional={"delta_bits": {"primary": 99}})
                    out.write(json.dumps(item) + "\n")

    for size in ("d768", "d1024"):
        for t in SAVES:
            save(size, t)
    for t in PREFIX["d1536"]:
        slope = 0.001 * math.log2(t / 768)
        save("d1536", t, dev=slope, fresh=3 * slope)
    return panels, save


def test_development_stop_is_fixed_across_forecasts_panels_and_bootstrap_draws(tmp_path, ledgers):
    panels, save = ledgers
    for t in TARGETS["d1536"]:
        _path(tmp_path, "p65", "d1536", t).write_text("sealed")
    blind = list(evaluate(tmp_path, *panels, "d1536", 1536))
    assert all(row.observed is None for row in blind)
    save("d1536", 1024, dev=0.0018, fresh=0.001)
    save("d1536", 1280, dev=0.00155, fresh=0.0013)
    save("d1536", 1536, dev=0.002, fresh=0.002)
    checked = list(evaluate(tmp_path, *panels, "d1536", 1536, verify=True))
    assert [(r.stop, r.forecast_delta) for r in checked] == [(r.stop, r.forecast_delta) for r in blind]
    rows = {(r.method, r.panel): r for r in checked}
    assert rows["hold", "development"].stop == 768
    assert rows["hold", "development"].token_ratio == 2
    dev = rows["log", "development"]
    fresh = rows["log", "fresh"]
    assert dev.stop == fresh.stop == 1280
    assert dev.token_ratio == pytest.approx(1.2)
    deficit = 0.001 * math.log2(1536 / 1280)
    assert dev.forecast_delta == pytest.approx({"4k": 0, "full": deficit, "G4": -deficit})
    assert fresh.forecast_delta["full"] == pytest.approx(3 * deficit)
    assert dev.observed.earliest == 1024
    assert dev.observed.passed
    full = dev.observed.delta["full"]
    assert (full.low, full.value, full.high) == pytest.approx((0.00036, 0.00045, 0.00072))
    # A draw passes if neither source drew the one-byte target twice.
    assert dev.observed.pass_fraction == pytest.approx(0.75**2, abs=0.03)
    assert fresh.observed.earliest == 1536
    assert fresh.observed.delta["G4"].value == pytest.approx(-0.0007)
    assert not fresh.observed.passed
    assert fresh.observed.pass_fraction == 0


def test_d2048_origin_cannot_pass_on_gain_alone(tmp_path, ledgers):
    panels, save = ledgers
    for t in (896, 1024):
        save("d1024", t)
    for t in TARGETS["d1536"]:
        save("d1536", t)
    for t in (*PREFIX["d2048"], *TARGETS["d2048"]):
        save("d2048", t, short_cost=0.0008 if t <= 4352 else 0.0)
    rows = list(evaluate(tmp_path, *panels, "d2048", 6144, verify=True))
    hold = next(r for r in rows if r.method == "hold" and r.panel == "fresh")
    assert hold.stop == 4096
    assert hold.token_ratio == 1.5
    assert hold.observed.earliest == 4608
    assert hold.observed.delta["G4"].value == pytest.approx(0.0008)
    assert not hold.observed.passed
    assert hold.observed.pass_fraction == 0


def test_d1536_late_endpoint_uses_extended_donor_only_when_needed(tmp_path, ledgers):
    panels, save = ledgers
    for t in (896, 1024):
        _path(tmp_path, "p65", "d1024", t).write_text("sealed")
    early = list(evaluate(tmp_path, *panels, "d1536", 2048))
    assert next(r for r in early if r.method == "fraction_nearest").stop == 768
    # At 2560 the mapped d1024 endpoint lies between 768 and 896.
    for t in (896, 1024):
        save("d1024", t, dev=0.002)
    late = list(evaluate(tmp_path, *panels, "d1536", 2560))
    assert {r.stop for r in late if r.method == "fraction_nearest"} == {2560}
