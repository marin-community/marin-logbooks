# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
import json
import math

import pytest

from .horizon import fit

BASE = "cg169-d768-65k-x1-128-aabb0011"
GROW = "cg169-d768-65k-x16-128-growing-aabb0022"
BASE_MORE = "cg169-d768-65k-x1-384-from128-ccdd0011"
GROW_MORE = "cg169-d768-65k-x16-384-growing-from128-ccdd0022"
UPDATES = [8, 32, 64, 128]


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def panel(tmp_path):
    rows = [
        dict(
            source=domain,
            uid=str(i),
            prompts={"full": f"long {i}", "4k": str(i)},
            target="a" * length,
            needles=2 if domain == "mrcr" else None,
            distance=None,
        )
        for domain in ("book", "code", "agent", "mrcr")
        for i, length in enumerate((1, 3))
    ]
    corpus = tmp_path / "panel.jsonl.gz"
    with gzip.open(corpus, "wt") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    return corpus


def _scores(corpus, run, update, *, bonus=0.0, qk=None, wrong_prompt=False, handoff=None):
    _, size, phase, weight, *_ = run.split("-")
    start = {("d512", "16k"): 3930, ("d512", "65k"): 5083, ("d768", "65k"): 14769, ("d2048", "65k"): 222836}[size, phase]
    if handoff is not None:
        start = handoff
    text = gzip.decompress(corpus.read_bytes()).decode()
    path = corpus.parent / f"{run}-u{update}.jsonl"
    with path.open("w") as f:
        for line in text.splitlines():
            doc = json.loads(line)
            i = int(doc["uid"])
            gain = 0.10 + i * 0.04 - 0.12 / math.sqrt(update) + bonus
            if doc["source"] == "mrcr":
                gain += 0.30
            if weight == "x16":
                gain += 0.03 if size == "d512" else 0.02
            length = len(doc["target"])
            for condition, prompt in doc["prompts"].items():
                bpb = 1.0 + i - (gain if condition == "full" else 0.0)
                row = dict(
                    uid=doc["uid"],
                    source=doc["source"],
                    condition=condition,
                    size=size,
                    stage=f"ctx{phase}",
                    checkpoint=f"root/grug/{run}/2026.12.23/checkpoints/step-{start + update}",
                    qk=qk,
                    bits=bpb * length,
                    n_bytes=length,
                    n_tokens=1,
                    target_hash=_hash(doc["target"]),
                    prompt_hash=_hash("changed" if wrong_prompt else prompt),
                    dataset_hash=_hash(text),
                    distance=None,
                    needles=doc["needles"],
                    greedy_exact=None,
                )
                f.write(json.dumps(row) + "\n")
    return path


def _gain(rows, series, reference=None, domain="book_code", model="power-0.5"):
    (result,) = [
        row
        for row in rows
        if (row.series, row.reference, row.domain, row.metric, row.model) == (series, reference, domain, "gain", model)
    ]
    return result


def test_direct_schedule_uses_the_4k_step_and_rejects_mixed_parents(panel):
    run = "cg169-d768-65k-x4-768-direct4k-ea09aa31"
    paths = [_scores(panel, run, t, handoff=11420) for t in UPDATES]
    result = _gain(fit({"direct": paths}, panel, UPDATES, 384), "direct")
    assert result.forecast.value == pytest.approx(0.13 - 0.12 / math.sqrt(384))
    mixed = run.replace("-direct4k", "-direct4k-p256")
    with pytest.raises(ValueError, match="exactly one 4K handoff"):
        fit({"direct": [_scores(panel, mixed, t, handoff=11420) for t in UPDATES]}, panel, UPDATES, 384)


def test_joint_forecasts_hold_verification_out_and_transfer_only_the_small_rung_effect(panel):
    series = {"base": [_scores(panel, BASE, t) for t in UPDATES], "grow": [_scores(panel, GROW, t) for t in UPDATES]}
    donors = {
        "base": _scores(panel, "cg169-d512-65k-x1-128-00000001", 128),
        "grow": _scores(panel, "cg169-d512-65k-x16-128-growing-00000002", 128),
    }
    blind = fit(series, panel, UPDATES, 384, donors=donors)
    base = _gain(blind, "base")
    assert base.forecast.value == pytest.approx(0.13 - 0.12 / math.sqrt(384))
    assert base.forecast.low < base.forecast.high
    assert _gain(blind, "base", domain="mrcr").forecast.value == pytest.approx(base.forecast.value + 0.30)
    assert all(r.actual is None and r.error is None for r in blind)

    results = fit(
        series,
        panel,
        UPDATES,
        384,
        donors=donors,
        verification={"base": _scores(panel, BASE_MORE, 384), "grow": _scores(panel, GROW_MORE, 384, bonus=0.003)},
        parents={BASE_MORE: BASE, GROW_MORE: GROW},
    )
    assert [r.forecast for r in results] == [r.forecast for r in blind]
    assert _gain(results, "base").absolute_error_minus_last.high < 0
    # Each document has the same treatment effect. Independent arm bootstraps
    # would introduce spurious uncertainty from the different document losses.
    contrast = _gain(results, "grow", "base")
    assert contrast.forecast.value == pytest.approx(0.02)
    assert contrast.actual_change.low == pytest.approx(0.003)
    assert (contrast.error.low, contrast.error.high) == pytest.approx((-0.003, -0.003))
    transferred = _gain(results, "grow", "base", model="carry-effect-d512-u128")
    assert transferred.error.value == pytest.approx(0.007)


def test_16k_continuation_inside_calibration_has_all_three_domains(panel):
    root = "cg169-d512-16k-x1-64-abcdef12"
    more = "cg169-d512-16k-x1-256-from64-abcdef13"
    paths = [_scores(panel, root if t <= 64 else more, t) for t in UPDATES]
    rows = fit({"run": paths}, panel, UPDATES, 256, parents={more: root})
    assert _gain(rows, "run", domain="natural").forecast.value == pytest.approx(0.13 - 0.12 / 16)


def test_wrong_parent_or_transition_and_shifted_doses_are_rejected(panel):
    paths = [_scores(panel, BASE, t) for t in UPDATES]
    outcome = {"base": _scores(panel, BASE_MORE, 384)}
    for parents in ({}, {BASE_MORE: GROW}):
        with pytest.raises(ValueError, match="Unverified continuation"):
            fit({"base": paths}, panel, UPDATES, 384, verification=outcome, parents=parents)
    wrong = BASE_MORE.replace("from128", "from64")
    with pytest.raises(ValueError, match="Unverified continuation"):
        fit(
            {"base": paths},
            panel,
            UPDATES,
            384,
            verification={"base": _scores(panel, wrong, 384)},
            parents={wrong: BASE},
        )
    with pytest.raises(ValueError, match="Expected update"):
        fit({"base": paths}, panel, [t + 1 for t in UPDATES], 384)


def test_settings_and_panel_must_match_at_verification(panel):
    paths = [_scores(panel, BASE, t) for t in UPDATES]
    for options, message in (({"qk": 1.48}, "Changed attention"), ({"wrong_prompt": True}, "Different evaluation")):
        with pytest.raises(ValueError, match=message):
            fit(
                {"base": paths},
                panel,
                UPDATES,
                384,
                verification={"base": _scores(panel, BASE_MORE, 384, **options)},
                parents={BASE_MORE: BASE},
            )


@pytest.mark.parametrize(
    ("run", "parent"),
    [("cg169-d2048-65k-x4-128-p2048-gb200-769e30cc", 2048), ("cg169-d512-65k-x4-184-p1153-a5c2447e", 1153)],
)
def test_pilot_handoff_measures_updates_from_the_actual_parent(panel, run, parent):
    prefix = [_scores(panel, run, n) for n in (8, 32, 64)]
    rows = fit({"trial": prefix}, panel, [8, 32, 64], 128)
    assert _gain(rows, "trial").forecast.value == pytest.approx(0.13 - 0.12 / math.sqrt(128))
    other = _scores(panel, run.replace(f"p{parent}", "p512"), 32)
    with pytest.raises(ValueError, match="outside the training segment"):
        fit({"trial": [prefix[0], other]}, panel, [8, 32], 128)


def test_transfer_learns_changes_at_the_same_two_doses_and_verifies_both_lineages(panel):
    donor_run = "cg169-d512-65k-x16-128-growing-aabb1234"
    donor_more = "cg169-d512-65k-x16-184-growing-from128-aabb1235"
    ref = "cg169-d512-65k-x1-184-aabb1236"
    paths = {"base": [_scores(panel, BASE, t) for t in UPDATES], "candidate": [_scores(panel, GROW, t) for t in UPDATES]}
    starts = {"base": _scores(panel, ref, 128), "candidate": _scores(panel, donor_run, 128)}
    ends = {"base": _scores(panel, ref, 184), "candidate": _scores(panel, donor_more, 184, bonus=0.006)}
    kwargs = dict(donors=starts, donor_ends=ends, parents={donor_more: donor_run})
    forecasts = fit(paths, panel, UPDATES, 184, **kwargs)
    # Donor effect .030 -> .036. The target effect starts at .020.
    delta = _gain(forecasts, "candidate", "base", model="increment-d512-u128")
    assert (delta.forecast.low, delta.forecast.high) == pytest.approx((0.026, 0.026))
    assert _gain(forecasts, "candidate", "base", model="blend-d512-u128").forecast.value == pytest.approx(0.023)
    checked = fit(
        paths,
        panel,
        UPDATES,
        184,
        donors=starts,
        donor_ends=ends,
        verification={"base": _scores(panel, BASE_MORE, 184), "candidate": _scores(panel, GROW_MORE, 184, bonus=0.006)},
        parents={donor_more: donor_run, BASE_MORE: BASE, GROW_MORE: GROW},
    )
    result = _gain(checked, "candidate", "base", model="increment-d512-u128")
    assert result.forecast == delta.forecast
    assert result.error.value == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="Unverified continuation"):
        fit(paths, panel, UPDATES, 184, donors=starts, donor_ends=ends)
    with pytest.raises(ValueError, match="Expected update"):
        fit(paths, panel, UPDATES, 256, **kwargs)
