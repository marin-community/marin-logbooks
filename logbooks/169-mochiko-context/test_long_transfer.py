# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pytest

from .corpus import TOKENIZER_REVISION
from .direct_transfer import Panel
from .long_transfer import EXTENSIONS, fit
from .normalized_transfer import CHILD, RUNS
from .testing_policy import ordinary_panel

HANDOFF = {"d768": 11420, "d1024": 30552, "d1536": 90767, "d2048": 220788}


@pytest.fixture
def pilots(tmp_path):
    templates = {}
    panels = []
    for tag, sources in (("p65", ("book", "code")), ("crossbooks65", ("book",)), ("project65", ("code",))):
        directory = tmp_path / tag
        directory.mkdir()
        docs = [(s, str(i), text, {"4k": [1], "full": [1]}) for s in sources for i, text in enumerate(("x", "é!"))]
        path, corpus = ordinary_panel(directory, docs)
        templates[tag] = [json.loads(line) for line in path.read_text().splitlines()]
        panels.append(Panel(corpus, templates[tag][0]["dataset_hash"]))

    def save(size, t, change):
        name = RUNS[size]
        if size == "d2048" and t > 2048:
            name = CHILD if t <= 4096 else EXTENSIONS[size]
        elif size != "d2048" and t > 768:
            name = EXTENSIONS[size]
        for tag, rows in templates.items():
            conditional = tag != "p65" and size == "d2048" and t != 1024
            stem = tag if tag == "p65" else ("cond" if conditional else "l") + tag
            suffix = "tok" if conditional else "a"
            path = tmp_path / f"cg169-{stem}-{size}-65x16gd4k-u{t}-{suffix}.jsonl"
            with path.open("w") as out:
                for row in reversed(rows) if t > 768 else rows:
                    n = row["n_bytes"]
                    code = row["source"] == "code"
                    short = 1 + 0.1 * code + 0.04 * (n == 3) + 0.2 * (tag == "p65")
                    gain = 0.04 + change * (2 if code else 1) * (1.3 if n == 1 else 0.9)
                    bits = n * (short - gain if row["condition"] == "full" else short)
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
                    if conditional:
                        item.update(tokenizer_revision=TOKENIZER_REVISION, conditional={"delta_bits": {"primary": 999}})
                    out.write(json.dumps(item) + "\n")
        return path

    for t in (8, 32, 64, 128, 256, 384, 512, 768):
        save("d768", t, 0.002 * max(0, math.log2(t / 128)))
        save("d1024", t, 0.004 * max(0, math.log2(t / 512)))
    for t in (128, 256, 384, 512, 768):
        save("d1536", t, 0.006 * (1 - math.sqrt(768 / t)))
    return panels, save


def _extra(save):
    for t in (896, 1024):
        save("d1024", t, 0.004 * math.log2(t / 512))


def test_moving_origin_forecasts_the_fourth_save_without_reading_it(tmp_path, pilots):
    panels, save = pilots
    for t in (1024, 1280):
        save("d1536", t, 0.003 * math.log2(t / 768))
    save("d1536", 1536, 0).write_text("sealed")
    rows = [
        r for r in fit(tmp_path, *panels, "d1536", origin=1280) if r.panel == "development" and r.domain == "book_code"
    ]
    assert {r.target for r in rows} == {1536, 1664, 1792, 2048}
    methods = {r.method: r for r in rows if r.target == 1536}
    assert methods["log"].forecast["G4"] == pytest.approx(0.04 + 1.5 * 0.003)
    assert methods["hold"].forecast["G4"] == pytest.approx(0.04 + 1.5 * 0.003 * math.log2(1280 / 768))
    assert methods["fraction"].donor_updates["d768"][0] == pytest.approx(1280 * 11420 / 90767)
    with pytest.raises(ValueError, match="Verification"):
        list(fit(tmp_path, *panels, "d1536", origin=1280, verify=(1024,)))


def test_fixed_origin_with_mapped_donor_kinks_rate_and_paired_document_effects(tmp_path, pilots):
    panels, save = pilots
    save("d1536", 1024, 0).write_text("sealed")
    blind = list(fit(tmp_path, *panels, "d1536"))
    assert all(r.actual is None for r in blind)
    assert {r.target for r in blind} == {1024, 1280, 1536, 1664, 1792, 2048}
    with pytest.raises(ValueError, match="extended-d1024"):
        list(fit(tmp_path, *panels, "d1536", verify=(2304,)))

    # The two mapped intervals start before the respective kinks and end above them.
    first = 0.002 * math.log2(1536 * 11420 / 90767 / 128)
    second = 0.004 * math.log2(1536 * 30552 / 90767 / 512)
    inverse = 0.006 * (1 - math.sqrt(0.5))
    blend = ((first + second) / 2 + inverse) / 2
    save("d1536", 1536, blend)
    checked = list(fit(tmp_path, *panels, "d1536", verify=(1536,)))
    assert [r.forecast for r in checked] == [r.forecast for r in blind]
    assert {r.target for r in checked if r.actual} == {1536}
    rows = {(r.panel, r.domain, r.method): r for r in checked if r.target == 1536}
    assert rows["development", "book", "fraction_nearest"].forecast["G4"] == pytest.approx(0.04 + second)
    assert rows["development", "book_code", "blend"].actual["4k"] == pytest.approx(1.28)
    pooled = rows["fresh", "book_code", "blend"]
    assert pooled.forecast == pytest.approx({"4k": 1.08, "full": 1.04 - 1.5 * blend, "G4": 0.04 + 1.5 * blend})
    assert pooled.minus_hold_max_error.high < 0
    assert (pooled.error["G4"].low, pooled.error["G4"].high) == pytest.approx((0, 0), abs=1e-12)

    # Sum of the discrete 5%-to-1% linear cooldown since the 4K handoff.
    def exposure(t):
        return t * 0.05 - 0.02 * t * (t - 1) / 30864

    w = (1 - math.sqrt(exposure(768) / exposure(1536))) / (math.sqrt(exposure(768) / exposure(256)) - 1)
    assert rows["fresh", "book", "rate"].forecast["G4"] == pytest.approx(0.04 + 0.006 * (math.sqrt(3) - 1) * w)

    _extra(save)
    extended = list(fit(tmp_path, *panels, "d1536", extended_d1024=True))
    assert [r.forecast for r in extended if r.target <= 2048] == [r.forecast for r in blind]
    last = next(r for r in extended if r.target == 2560 and r.method == "fraction")
    assert last.donor_updates["d1024"][1] == pytest.approx(2560 * 30552 / 90767)


@pytest.fixture
def large(pilots):
    panels, save = pilots
    _extra(save)
    for t in (1024, 1280, 1536, 1664, 1792, 2048, 2304, 2560):
        save("d1536", t, 0.008 * math.log2(t / 768))
    for t in (512, 1024, 1850, 2048, 2362, 3072, 3386, 4096, 6144):
        path = save("d2048", t, 0.004 * math.log2(t / 4096) if t >= 3072 else 0.1)
    return panels, path


def test_late_native_losses_and_third_donor_contribution(tmp_path, large):
    panels, _ = large
    results = fit(tmp_path, *panels, "d2048", verify=(6144,))
    rows = {r.method: r for r in results if r.target == 6144 and r.panel == "fresh" and r.domain == "book"}
    assert rows["log"].max_absolute_error < 1e-12
    for method, slope in (("fraction", 0.014 / 3), ("fraction_nearest", 0.008), ("fraction_without_d1536", 0.003)):
        assert rows[method].forecast["G4"] == pytest.approx(0.04 + slope * math.log2(1.5))
    assert set(rows["blend_without_d1536"].donor_updates) == {"d768", "d1024"}
    assert rows["fraction"].donor_updates["d1536"][1] == pytest.approx(6144 * 90767 / 220788)
    assert rows["blend"].origin_pilot == CHILD
    assert rows["blend"].target_pilot == EXTENSIONS["d2048"]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("d3b77102", "88888888", "Unverified continuation"),
        ('"token_bits": [', '"token_bits": [3, ', "per-token losses"),
        ('"prompt_hash": "', '"prompt_hash": "other-', "Different evaluation inputs"),
    ],
)
def test_reject_wrong_continuation_and_mismatched_native_scores(tmp_path, large, old, new, message):
    panels, path = large
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError, match=message):
        list(fit(tmp_path, *panels, "d2048", verify=(6144,)))
