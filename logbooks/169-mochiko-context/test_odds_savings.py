# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pytest

from . import odds_transfer as odds
from .corpus import TOKENIZER_REVISION
from .direct_transfer import Panel
from .long_transfer import EXTENSIONS
from .normalized_transfer import RUNS
from .odds_savings import fit
from .testing_policy import ordinary_panel

HANDOFF = {"d768": 11420, "d1024": 30552, "d1536": 90767, "d2048": 220788}


@pytest.fixture
def pilots(tmp_path):
    templates, panels = {}, []
    for tag, sources in (("p65", ("book", "code")), ("crossbooks65", ("book",)), ("project65", ("code",))):
        directory = tmp_path / tag
        directory.mkdir()
        docs = [(s, str(i), text, {"4k": [1], "full": [1]}) for s in sources for i, text in enumerate(("x", "é!"))]
        path, corpus = ordinary_panel(directory, docs)
        templates[tag] = [json.loads(line) for line in path.read_text().splitlines()]
        panels.append(Panel(corpus, templates[tag][0]["dataset_hash"]))

    def save(size, w, t, short, full, *, fresh_short=None):
        name = RUNS[size] if w == 16 else odds.PILOTS[size, w]
        if (size, w, t) == ("d1536", 16, 1024):
            name = EXTENSIONS[size]
        for tag, rows in templates.items():
            conditional = tag != "p65" and size == "d2048" and w == 16 and t in (512, 1850, 2048)
            stem = tag if tag == "p65" else ("cond" if conditional else "l") + tag
            suffix = "tok" if conditional else "a"
            path = tmp_path / f"cg169-{stem}-{size}-65x{w}gd4k-u{t}-{suffix}.jsonl"
            with path.open("w") as stream:
                for row in rows if w == 16 else reversed(rows):
                    early = fresh_short if tag != "p65" and fresh_short is not None else short
                    change = early if row["condition"] == "4k" else full
                    scale = (1.3 if row["n_bytes"] == 1 else 0.9) * (0.5 if row["source"] == "book" else 1.5)
                    bits = (0.7 + change * scale) * row["n_bytes"]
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
                    stream.write(json.dumps(item) + "\n")

    for size, steps in (("d768", (64, 128)), ("d1024", (256, 384)), ("d1536", (768, 1024))):
        for t in steps:
            shift = 0.00001 * math.log(t / 256)
            save(size, 16, t, 0, 0)
            save(size, 8, t, 0.001 + shift, 0.0008 + shift)
            save(size, 4, t, 0, -0.002)
    save("d2048", 16, 512, 0.002, 0.002)
    save("d2048", 16, 768, -0.001, 0)
    save("d2048", 16, 1024, 0.0007, 0.0002, fresh_short=0.0016)
    save("d2048", 16, 1536, 0.0004, 0.00035)
    save("d2048", 16, 1850, 0.00005, 0.00004)
    save("d2048", 16, 2048, 0, 0)
    return panels, save


def test_fraction_matches_odds_transfer_and_selection_is_locked_before_each_reveal(tmp_path, pilots):
    panels, save = pilots
    blind = list(fit(tmp_path, *panels))
    expected = {
        r.panel: r.forecasts["fraction"].delta
        for r in odds.fit(tmp_path, *panels, "d2048", targets=(2048,))
        if r.domain == "book_code"
    }
    for result in blind:
        for tag, comparison in result.forecasts["fraction"].panels.items():
            effect = {k: v.value for k, v in comparison.reference_minus_16x_at_2048.items()}
            assert effect == expected[tag][result.reference_arm]
        assert not result.verified
    eight, four = blind
    fraction = eight.forecasts["fraction"]
    assert fraction.choice.update_16x == 1024 and fraction.choice.token_ratio == 2
    assert not fraction.panels["development"].stops[768].passed
    assert not fraction.panels["fresh"].stops[1024].passed
    assert four.forecasts["fraction"].choice.update_16x is None
    assert four.forecasts["fraction"].choice.token_ratio == 1
    zero = eight.forecasts["zero"]
    assert zero.choice.update_16x == 1536
    assert 0.91 < zero.panels["development"].stops[1536].joint_pass_fraction < 0.96

    save("d2048", 8, 2048, 0.001, 0.0008)
    partial, hidden = list(fit(tmp_path, *panels, verify_arms=(8,)))
    assert partial.forecasts == eight.forecasts and hidden == four
    assert partial.verified["development"].fixed_decisions["fraction"].fraction_saved == 0.5
    fresh = partial.verified["fresh"]
    assert fresh.fixed_decisions["fraction"].passed is False
    assert fresh.fixed_decisions["fraction"].fraction_saved is None
    assert fresh.oracle.token_ratio == pytest.approx(2048 / 1536)
    save("d2048", 4, 2048, 0.0001, 0)
    both = list(fit(tmp_path, *panels, verify_arms=(8, 4)))
    assert both[0].forecasts == eight.forecasts and both[1].forecasts == four.forecasts
    assert both[1].verified["development"].fixed_decisions["fraction"].passed is None


def test_development_selection_can_reveal_4x_without_8x_or_fresh_documents(tmp_path, pilots):
    panels, save = pilots
    save("d2048", 4, 2048, 0, -0.002)
    (tmp_path / "cg169-lcrossbooks65-d2048-65x16gd4k-u768-a.jsonl").write_text("sealed")
    eight, four = list(fit(tmp_path, panels[0], verify_arms=(4,)))
    assert not eight.verified
    assert eight.forecasts["fraction"].choice.update_16x == 1024
    assert set(four.verified) == {"development"}
    assert four.verified["development"].oracle.update_16x is None
    assert four.verified["development"].fixed_decisions["zero"].token_ratio is None


def test_rejects_changed_input_on_new_holdout_stop_even_if_it_would_not_win(tmp_path, pilots):
    panels, _ = pilots
    path = tmp_path / "cg169-lproject65-d2048-65x16gd4k-u1536-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["prompt_hash"] = "different"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        list(fit(tmp_path, *panels))
