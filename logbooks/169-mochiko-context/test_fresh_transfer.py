# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pytest

from .corpus import TOKENIZER_REVISION
from .direct_transfer import Panel
from .fresh_transfer import fit
from .normalized_transfer import CHILD, RUNS
from .testing_policy import ordinary_panel

HANDOFF = {"d768": 11420, "d1024": 30552, "d1536": 90767, "d2048": 220788}


@pytest.fixture
def fresh(tmp_path):
    panels = []
    templates = {}
    for source, tag in (("book", "crossbooks65"), ("code", "project65")):
        directory = tmp_path / tag
        directory.mkdir()
        path, corpus = ordinary_panel(
            directory,
            [(source, str(i), text, {"4k": [1], "16k": [1], "full": [1]}) for i, text in enumerate(("x", "é!"))],
        )
        templates[tag] = [json.loads(line) for line in path.read_text().splitlines()]
        panels.append(Panel(corpus, templates[tag][0]["dataset_hash"]))

    def write(size, t, change=0.0, *, conditional=False):
        name = CHILD if size == "d2048" and t > 2048 else RUNS[size]
        for tag, rows in templates.items():
            stem, suffix = ("cond", "tok") if conditional else ("l", "a")
            path = tmp_path / f"cg169-{stem}{tag}-{size}-65x16gd4k-u{t}-{suffix}.jsonl"
            with path.open("w") as out:
                for row in reversed(rows) if t >= 512 else rows:
                    if conditional and row["condition"] == "16k":
                        continue
                    n = row["n_bytes"]
                    code = row["source"] == "code"
                    short = 1 + 0.1 * code + 0.04 * (n == 3)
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

    def donor(size, slope):
        for t in (8, 32, 64, 128, 256, 384, 512, 768):
            write(size, t, slope * max(0, math.log2(t / 64)))

    donor("d768", 0.002)
    donor("d1024", 0.004)
    return panels, write, donor


def test_transfer_pairs_docs_across_widths_and_keeps_unrequested_recipient_scores_sealed(tmp_path, fresh):
    panels, write, _ = fresh
    for t in (32, 64, 128):
        write("d1536", t)
    for t in (256, 512, 768):
        write("d1536", t).write_text("sealed")
    blind = list(fit(tmp_path, *panels, "d1536", 128))
    # Both normalized origins precede the kink at 64. The two mapped endpoints
    # fall just above 64 and between 128 and 256 in the smaller runs.
    change = (0.002 * math.log2(8 * 11420 / 90767) + 0.004 * math.log2(8 * 30552 / 90767)) / 2
    write("d1536", 512, change)
    checked = list(fit(tmp_path, *panels, "d1536", 128, verify=(512,)))
    assert all(row.actual is None for row in blind)
    assert [r.forecast for r in blind] == [r.forecast for r in checked]
    assert {r.target for r in checked if r.actual} == {512}
    rows = {(r.domain, r.method): r for r in checked if r.target == 512}
    assert rows["book", "fraction"].forecast["G4"] == pytest.approx(0.04 + change)
    assert rows["code", "fraction"].forecast["G4"] == pytest.approx(0.04 + 2 * change)
    pooled = rows["book_code", "fraction"]
    assert pooled.forecast == pytest.approx({"4k": 1.08, "full": 1.04 - 1.5 * change, "G4": 0.04 + 1.5 * change})
    assert rows["book_code", "raw"].forecast["G4"] == pytest.approx(0.049)
    assert pooled.minus_raw_max_error.high < 0
    assert pooled.error["G4"].low == pytest.approx(0, abs=1e-12)
    assert pooled.error["G4"].high == pytest.approx(0, abs=1e-12)


def test_large_width_mixes_native_and_conditional_views_with_supported_donors_only(tmp_path, fresh):
    panels, write, donor = fresh
    donor("d1536", 0.005)
    for t in (64, 128, 256, 1024):
        write("d2048", t)
    write("d2048", 512, 0.002, conditional=True)
    write("d2048", 3072, 0.006, conditional=True)
    results = fit(tmp_path, *panels, "d2048", 256, verify=(512, 1024, 3072), include_d1536=True)
    rows = {(r.target, r.method): r for r in results if r.domain == "book_code"}
    assert rows[512, "fraction"].actual["G4"] == pytest.approx(0.043)
    assert rows[1024, "fraction"].actual["full"] == pytest.approx(1.04)
    assert set(rows[1024, "exposure"].donor_pilots) == {"d768", "d1024", "d1536"}
    late = rows[3072, "fraction"]
    assert late.actual["full"] == pytest.approx(1.031)
    assert late.target_pilot == CHILD
    assert set(late.donor_pilots) == {"d768", "d1024"}
    assert late.minus_raw_max_error is None


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("8d8ebbf4", "99999999", "Unverified continuation"),
        ('"token_bits": [', '"token_bits": [3, ', "per-token losses"),
        ('"prompt_hash": "', '"prompt_hash": "other-', "Different evaluation inputs"),
    ],
)
def test_late_verification_rejects_wrong_lineage_or_mismatched_losses(tmp_path, fresh, old, new, message):
    panels, write, _ = fresh
    for t in (32, 64, 128):
        write("d2048", t)
    path = write("d2048", 2362, conditional=True)
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError, match=message):
        list(fit(tmp_path, *panels, "d2048", 128, verify=(2362,)))
