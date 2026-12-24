# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict
from math import sqrt

import numpy as np
import pytest

from .direct_transfer import Panel
from .shuffle_variation import PILOTS, SEEDS, WEIGHTS, draws, fit
from .testing_policy import ordinary_panel

HANDOFF = {"d768": 11420, "d1024": 30552, "d1536": 90767}


@pytest.fixture
def pilots(tmp_path):
    panels, templates = [], {}
    for tag, sources in (("p65", ("book", "code")), ("lcrossbooks65", ("book",)), ("lproject65", ("code",))):
        directory = tmp_path / tag
        directory.mkdir()
        docs = [
            (source, uid, text * (2 if source == "code" else 1), {"4k": [1], "full": [1]})
            for source in sources
            for uid, text in (("a", "x"), ("b", "é!"))
        ]
        path, corpus = ordinary_panel(directory, docs)
        templates[tag] = [json.loads(line) for line in path.read_text().splitlines()]
        panels.append(Panel(corpus, templates[tag][0]["dataset_hash"]))

    def save(size, t):
        for tag, rows in templates.items():
            for seed in SEEDS:
                j = seed - 65537
                suffix = f"s{seed}" if seed != 65536 else ""
                for w in WEIGHTS:
                    path = tmp_path / f"cg169-{tag}-{size}-65x{w}gd4k{suffix}-u{t}-a.jsonl"
                    name = PILOTS[size, seed, w]
                    with path.open("w") as out:
                        for row in rows if (w == 16) == (j == 0) else reversed(rows):
                            big = row["uid"] == "b"
                            loss = 1 + t / 10000 + 0.02 * j + 0.4 * big
                            if row["condition"] == "4k":
                                loss += 0.1 + 0.001 * (w == 8 and j == 1)
                            elif w == 8:
                                # Seed-specific document noise cancels only when paired across seeds.
                                effect = (0.001 if j == 0 else -0.002) + j * (-0.001 if big else 0.003)
                                loss += effect * (2 if row["source"] == "code" else 1)
                            bits = loss * row["n_bytes"]
                            item = dict(
                                row,
                                size=size,
                                stage="ctx65k",
                                checkpoint=f"root/grug/{name}/2026.12.23/checkpoints/step-{HANDOFF[size]+t}",
                                qk=1.48,
                                log_scaling_n_floor=16384,
                                log_scaling_alpha=0.2,
                                log_scaling_power=1.0,
                                bits=bits,
                                token_bits=[bits],
                            )
                            out.write(json.dumps(item) + "\n")

    return panels, save


def test_document_interval_is_conditional_on_three_paired_shuffles(tmp_path, pilots):
    panels, save = pilots
    save("d768", 128)
    (tmp_path / "cg169-p65-d768-65x16gd4k-u256-a.jsonl").write_text("sealed")
    results = list(fit(tmp_path, *panels, "d768", targets=(128,)))
    assert len(results) == 6
    for r in results:
        json.dumps(asdict(r), allow_nan=False)
        base = r.native_16["full"]
        assert base.mean.value == pytest.approx(1.3128)
        assert base.seed_sd == pytest.approx(0.02)
        assert base.seed_se == pytest.approx(0.02 / sqrt(3))
        assert base.document_se > base.seed_se
        assert base.mean.low < base.mean.value < base.mean.high
        factor = {"book": 1, "code": 2, "book_code": 1.5}[r.domain]
        effect = r.delta_8_minus_16["full"]
        assert effect.by_seed == pytest.approx({65536: -0.002 * factor, 65537: 0.001 * factor, 65538: -0.002 * factor})
        assert effect.seed_range == pytest.approx((-0.002 * factor, 0.001 * factor))
        assert effect.seed_sd == pytest.approx(sqrt(3) * 0.001 * factor)
        assert effect.seed_se == pytest.approx(0.001 * factor)
        assert effect.document_se < 1e-14
        assert (effect.mean.low, effect.mean.high) == pytest.approx((-0.001 * factor,) * 2)
        assert r.native_8["full"].mean.value == pytest.approx(base.mean.value - 0.001 * factor)
        assert r.delta_8_minus_16["G4"].mean.value == pytest.approx(0.001 / 3 + 0.001 * factor)
        # The third seed's full BPB improves, but its 4K cost fails the guard.
        assert r.choice_by_seed == {65536: 8, 65537: 16, 65538: 16}
        assert r.choice_on_mean == 8
        assert r.document_fraction_choosing_8 == 1


def test_draws_pair_across_widths_and_checkpoints_and_ignore_unrequested_steps(tmp_path, pilots):
    panels, save = pilots
    for size, last in (("d1024", 384), ("d1536", 768)):
        save(size, 128)
        save(size, last)
    a = draws(tmp_path, *panels, "d1024", targets=(128, 384))
    b = draws(tmp_path, *panels, "d1536", targets=(768, 128))
    last_only = draws(tmp_path, *panels, "d1024", targets=(384,))
    for (panel, domain, t), values in last_only.items():
        np.testing.assert_array_equal(values, a[panel, domain, t])
        np.testing.assert_array_equal(a[panel, domain, 128], b[panel, domain, 128])
        # The checkpoint shift is constant for every document, shuffle and weight.
        shift = b[panel, domain, 768] - values
        np.testing.assert_allclose(shift[..., :2], 0.0384, atol=1e-14, rtol=0)
        np.testing.assert_allclose(shift[..., 2], 0, atol=1e-14)


@pytest.mark.parametrize(
    ("before", "after", "error"),
    [
        ("a67c0350", "56414960", "Unexpected pilot"),
        ('"qk": 1.48', '"qk": 1.3', "Unexpected pilot"),
        ("step-11548", "step-11549", "Expected update"),
        ('"n_tokens": 1', '"n_tokens": 2', "token counts"),
        ('"prompt_hash": "', '"prompt_hash": "bad', "Different evaluation inputs"),
    ],
)
def test_rejects_wrong_seed_or_misaligned_target(tmp_path, pilots, before, after, error):
    panels, save = pilots
    save("d768", 128)
    path = tmp_path / "cg169-lproject65-d768-65x8gd4ks65537-u128-a.jsonl"
    path.write_text(path.read_text().replace(before, after))
    with pytest.raises(ValueError, match=error):
        list(fit(tmp_path, *panels, "d768", targets=(128,)))
