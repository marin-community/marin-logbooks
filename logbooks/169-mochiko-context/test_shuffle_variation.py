# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Callable
from dataclasses import asdict
from math import log, sqrt

import numpy as np
import pytest

from .direct_transfer import Panel
from .shuffle_transfer import fit as transfer
from .shuffle_variation import PILOTS, SEEDS, WEIGHTS, draws, fit
from .testing_policy import ordinary_panel

HANDOFF = {"d768": 11420, "d1024": 30552, "d1536": 90767}
type Pilots = tuple[tuple[Panel, Panel, Panel], Callable[..., None]]


@pytest.fixture
def pilots(tmp_path) -> Pilots:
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

    def save(size, t, *, drift=0.0):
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
                                loss += drift * (j + 2) * t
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

    development, books, code = panels
    return (development, books, code), save


def test_document_interval_is_conditional_on_three_paired_shuffles(tmp_path, pilots: Pilots):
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


def test_draws_pair_across_widths_and_checkpoints_and_ignore_unrequested_steps(tmp_path, pilots: Pilots):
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
def test_rejects_wrong_seed_or_misaligned_target(tmp_path, pilots: Pilots, before, after, error):
    panels, save = pilots
    save("d768", 128)
    path = tmp_path / "cg169-lproject65-d768-65x8gd4ks65537-u128-a.jsonl"
    path.write_text(path.read_text().replace(before, after))
    with pytest.raises(ValueError, match=error):
        list(fit(tmp_path, *panels, "d768", targets=(128,)))


def test_transfer_freezes_before_verification_and_pairs_errors_across_seeds(tmp_path, pilots: Pilots):
    panels, save = pilots
    save("d768", 32)
    save("d768", 64)
    (tmp_path / "cg169-p65-d1024-65x16gd4k-u128-a.jsonl").write_text("sealed")
    blind = list(transfer(tmp_path, *panels, "d1024", target=128))
    assert len(blind) == 6 * 5
    assert all(row.output == "delta" and row.observed is None and row.error is None for row in blind)
    save("d1024", 128)
    checked = list(transfer(tmp_path, *panels, "d1024", target=128, verify=True))
    assert [r.prediction for r in blind] == [r.prediction for r in checked]
    for row in checked:
        json.dumps(asdict(row), allow_nan=False)
    results = {r.method: r for r in checked if r.panel == "fresh" and r.domain == "book_code"}

    def full_by_seed(method):
        return [results[method].prediction.by_seed[seed]["full"].value for seed in SEEDS]

    assert full_by_seed("pool") == pytest.approx([-0.0015] * 3)
    assert full_by_seed("original") == pytest.approx([-0.003] * 3)
    assert full_by_seed("same_seed") == pytest.approx([-0.003, 0.0015, -0.003])
    assert full_by_seed("other_seeds") == pytest.approx([-0.00075, -0.003, -0.00075])
    same, zero = results["same_seed"], results["zero"]
    assert zero.prediction.choice_on_mean == 16
    assert same.prediction.choice_by_seed == same.observed.choice_by_seed == {65536: 8, 65537: 16, 65538: 16}
    assert same.prediction.choice_on_mean == 8
    # The new seeds have worst absolute errors .0015 and .004. The mean
    # across all three cancels the opposing document effects exactly.
    err = zero.error
    assert err.new_seed_mean_max_error.value == pytest.approx(0.00275)
    assert err.max_error_of_mean.value == pytest.approx(0.0015 + 0.001 / 3)
    assert same.error.new_seed_mean_max_error.high < 1e-14
    assert same.error.max_error_of_mean_minus_zero.high == pytest.approx(-err.max_error_of_mean.value)
    assert same.error.new_seed_mean_max_error_minus_zero.low == pytest.approx(-err.new_seed_mean_max_error.high)


def test_origin_anchors_each_arm_and_seed_using_two_donors_at_equal_fractions(tmp_path, pilots: Pilots):
    panels, save = pilots
    drift = {"d768": 0.00001, "d1024": 0.000012}
    brackets = {"d768": ((8, 32), (64, 128)), "d1024": ((32, 64), (128, 256))}
    for size, (early, late) in brackets.items():
        for t in (*early, *late):
            save(size, t, drift=drift[size])
    save("d1536", 128)
    (tmp_path / "cg169-p65-d1536-65x16gd4k-u512-a.jsonl").write_text("sealed")

    def report(verify):
        rows = transfer(tmp_path, *panels, "d1536", origin=128, target=512, verify=verify)
        return {(r.method, r.output): r for r in rows if r.panel == "development" and r.domain == "book_code"}

    before = report(False)
    save("d1536", 512)
    checked = report(True)
    assert {k: r.prediction for k, r in before.items()} == {k: r.prediction for k, r in checked.items()}

    def effective(size, t, pair):
        lo, hi = pair
        at = t * HANDOFF[size] / HANDOFF["d1536"]
        return lo + (hi - lo) * log(at / lo, hi / lo)

    changes = {s: effective(s, 512, b) - effective(s, 128, a) for s, (a, b) in brackets.items()}
    base = sum(changes.values()) / 2 / 10000
    extra = sum(drift[s] * dt for s, dt in changes.items()) / 2
    for i, seed in enumerate(SEEDS):
        anchor = 1.3128 + (i - 1) * 0.02
        offset = 0.0015 if i == 1 else -0.003
        control = checked["same_seed", "native_16"]
        treatment = checked["same_seed", "native_8"]
        assert control.prediction.by_seed[seed]["full"].value == pytest.approx(anchor + base)
        assert treatment.prediction.by_seed[seed]["full"].value == pytest.approx(
            anchor + offset + base + extra * (i + 1)
        )
        assert treatment.observed.by_seed[seed]["full"].value == pytest.approx(anchor + offset + 0.0384)
        hold = checked["zero", "native_8"]
        assert hold.prediction.by_seed[seed]["full"].value == pytest.approx(anchor + offset)
    # The direct delta includes the donor's initial treatment effect. The
    # native forecast preserves the recipient's own effect at the origin.
    assert checked["pool", "delta"].prediction.choice_by_seed[65536] == 16
    for output in ("native_8", "native_16"):
        assert checked["pool", output].prediction.choice_by_seed[65536] == 8
    assert checked["zero", "native_16"].error.max_error_of_mean.value == pytest.approx(0.0384)
    assert control.error.new_seed_mean_max_error_minus_zero.high == pytest.approx(-base)


def test_transfer_requires_supported_donor_at_both_endpoints(tmp_path, pilots: Pilots):
    panels, _ = pilots
    with pytest.raises(ValueError, match="common donor support"):
        list(transfer(tmp_path, *panels, "d1024", target=128, origin=8))
    with pytest.raises(ValueError, match="common donor support"):
        list(transfer(tmp_path, *panels, "d1024", target=8))
    with pytest.raises(ValueError, match="earlier than target"):
        list(transfer(tmp_path, *panels, "d1536", target=128, origin=128))
