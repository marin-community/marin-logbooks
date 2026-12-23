# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .corpus import Example
from .exposure import fit
from .long_agents import write_panel
from .prefix_swap import _hash


@pytest.fixture
def panel(tmp_path):
    prompts = {"4k": "s", "64k": "medium s", "full": "long medium s"}
    docs = [
        Example(source, str(i), prompts, "a" * n)
        for i, (source, n) in enumerate((("book", 1), ("book", 3), ("code", 6)))
    ]
    corpus = tmp_path / "panel.gz"
    digest = write_panel(corpus, docs)

    def save(run, handoff, t, gain):
        _, size, stage, *_ = run.split("-")
        path = tmp_path / f"{run}-u{t}.jsonl"
        with path.open("w") as out:
            for doc in docs:
                # The books' pooled offset is .03 and code contributes .08.
                losses = {"4k": 1.0, "64k": 0.96, "full": 1.0 - gain - 0.04 * int(doc.uid)}
                length = len(doc.target.encode())
                for cap, loss in losses.items():
                    row = dict(
                        size=size,
                        stage=f"ctx{stage}",
                        checkpoint=f"root/{run}/version/checkpoints/step-{handoff + t}",
                        dataset_hash=digest,
                        source=doc.source,
                        uid=doc.uid,
                        condition=cap,
                        target_hash=_hash(doc.target),
                        prompt_hash=_hash(doc.prompts[cap]),
                        n_tokens=1,
                        n_bytes=length,
                        bits=loss * length,
                        distance=None,
                        needles=None,
                        greedy_exact=None,
                    )
                    out.write(json.dumps(row) + "\n")
        return path

    return corpus, save


def test_direct_unseen_endpoint_leaves_forecast_fixed_and_preserves_paired_deltas(panel):
    corpus, save = panel
    pilot = "cg169-d2048-65k-x16-384-direct4k-growing-gb200-11111111"
    child = "cg169-d2048-65k-x16-2048-direct4k-growing-gb200-from384-22222222"
    updates = [8, 32, 64, 128, 256, 384]
    gains = [0.01, 0.02, 0.025, 0.02864, 0.03073, 0.03209]
    files = [save(pilot, 220788, t, g) for t, g in zip(updates, gains, strict=True)]
    blind = fit(files, corpus, updates, 1024)
    endpoint = save(child, 220788, 1024, 0.0348)
    with pytest.raises(ValueError, match="Unverified continuation"):
        fit(files, corpus, updates, 1024, verify=endpoint)
    verified = fit(files, corpus, updates, 1024, verify=endpoint, parents={child: pilot})
    assert [r.forecast for r in blind] == [r.forecast for r in verified]
    short, full, gain = verified
    assert gain.anchors == (128, 384)
    assert gain.forecast["hold"].value == pytest.approx(0.03209 + 0.055)
    assert gain.forecast["hold"].low < gain.forecast["hold"].high
    assert gain.forecast["rate"].value == pytest.approx(0.03391481068 + 0.055)
    assert gain.forecast["steps"].value > gain.forecast["rate"].value
    assert gain.forecast["inverse_root"].value != pytest.approx(gain.forecast["steps"].value)
    assert gain.error is not None and gain.rate_absolute_error_minus_method is not None
    assert gain.error["rate"].value == pytest.approx(0.03391481068 - 0.0348)
    diff = gain.rate_absolute_error_minus_method["hold"]
    assert (diff.low, diff.high) == pytest.approx([-0.00182481068] * 2)
    assert full.forecast["rate"].value + gain.forecast["rate"].value == pytest.approx(short.forecast["rate"].value)


@pytest.mark.parametrize(
    "run,handoff,offset,duration,target",
    [
        ("cg169-d768-65k-x4-534-aaaa1111", 14769, 3349, 3883, 534),
        ("cg169-d768-65k-x16-640-p128-growing-aaaa2222", 11548, 128, 3883, 640),
        ("cg169-d2048-65k-x16-512-p2048-growing-gb200-aaaa3333", 222836, 2048, 75075, 2048),
        ("cg169-d768-262k-x4-95-aaaa4444", 15303, 3883, 3978, 95),
        ("cg169-d2048-262k-x16-32-s224884-inherit-gb200-aaaa5555", 224884, 4096, 76908, 1833),
    ],
)
def test_absolute_optimizer_clock_with_actual_phase_offsets(panel, run, handoff, offset, duration, target):
    corpus, save = panel
    paths = [save(run, handoff, 8, 0.05), save(run, handoff, 32, 0.06)]
    short, _, gain = fit(paths, corpus, [8, 32], target)
    # Independently sum the ladder's linear extension from 5% to 1% of peak.
    expected = sum(0.05 - 0.04 * k / duration for k in range(offset, offset + target))
    assert gain.exposure[target] == pytest.approx(expected)
    if "262k" in run:
        assert short.forecast["hold"].value == pytest.approx(0.96)
        assert gain.forecast["hold"].value == pytest.approx(0.06 + 0.03 - 0.04)
        with pytest.raises(ValueError, match="outside the phase budget"):
            fit(paths, corpus, [8, 32], target + 1)
    else:
        assert short.forecast["hold"].value == pytest.approx(1.0)
        assert gain.forecast["hold"].value == pytest.approx(0.06 + 0.055)


def test_independent_bank_schedule_has_no_single_exposure_clock(panel):
    corpus, save = panel
    run = "cg169-d768-65k-x16-256-direct4k-growing-bank0p25-aaaa5555"
    paths = [save(run, 11420, t, 0.03) for t in (8, 32)]
    with pytest.raises(ValueError, match="single learning-rate schedule"):
        fit(paths, corpus, [8, 32], 256)
