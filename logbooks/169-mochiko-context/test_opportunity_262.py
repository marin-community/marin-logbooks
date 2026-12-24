# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .direct_262 import PILOTS
from .direct_transfer import Panel
from .long_transfer import EXTENSIONS
from .normalized_transfer import CHILD, RUNS
from .opportunity_262 import compare
from .testing_policy import ordinary_panel
from .train import PUBLISHED_PREFIX

HANDOFF = {"d768": 11420, "d1024": 30552, "d1536": 90767, "d2048": 220788}
ORIGIN = {"d768": 256, "d1024": 512, "d1536": 1664, "d2048": 4096}


@pytest.fixture
def books(tmp_path):
    caps = {"4k": [1], "64k": [1], "full": [1]}
    raw, corpus = ordinary_panel(tmp_path, [("book", "a", "x", caps), ("book", "b", "yé", caps)])
    rows = [json.loads(line) for line in raw.read_text().splitlines()]

    def save(size, offset, drift, *, switch=False):
        t = ORIGIN[size] + offset
        if switch:
            name = PILOTS[size]
            label = f"262x16dir-u{offset}"
        else:
            name = RUNS[size] if size in ("d768", "d1024") else EXTENSIONS[size]
            if size == "d2048" and not offset:
                name = CHILD
            if size == "d1024" and t > 768:
                name = EXTENSIONS[size]
            label = f"65dir-u{t}" if offset else "65dir"
        path = tmp_path / f"cg169-b262-{size}-{label}-a.jsonl"
        with path.open("w") as out:
            for row in reversed(rows) if switch else rows:
                # The shared drift is heterogeneous across titles with byte-weighted mean drift.
                n = row["n_bytes"]
                effect = drift * (1.3 if n == 1 else 0.9)
                level = {
                    "4k": 0.85 + effect + 0.0003 * switch,
                    "64k": 0.82 - effect - 0.0004 * switch,
                    "full": 0.8 - 2 * effect - 0.0002 * switch,
                }
                item = dict(
                    row,
                    size=size,
                    checkpoint=f"{PUBLISHED_PREFIX}/grug/{name}/2026.12.23/checkpoints/step-{HANDOFF[size] + t}",
                    stage="ctx262k",
                    qk=1.48,
                    log_scaling_n_floor=16384,
                    log_scaling_alpha=0.2,
                    log_scaling_power=1.0,
                    bits=n * level[row["condition"]],
                )
                out.write(json.dumps(item) + "\n")
        return path

    return Panel(corpus, rows[0]["dataset_hash"]), save


@pytest.mark.parametrize(
    ("size", "target", "observed", "bracket", "weight", "expected"),
    [
        ("d768", 95, {128: 0.0128}, (0, 128), 95 / 128, 0.0095),
        ("d1024", 254, {256: 0.0256}, (0, 256), 254 / 256, 0.0254),
        ("d1536", 754, {128: 0.02, 384: 0.03, 640: 0.006, 896: 0.014}, (640, 896), 114 / 256, 0.0095625),
        ("d2048", 128, {256: 0.002, 512: 0.05}, (0, 256), 0.5, 0.001),
    ],
)
def test_added_token_interpolation_preserves_shared_book_noise_and_sensitivity(
    tmp_path, books, size, target, observed, bracket, weight, expected
):
    panel, save = books
    save(size, 0, 0)
    for t, drift in observed.items():
        save(size, t, drift)
    save(size, target, expected, switch=True)
    result = compare(tmp_path, panel, size, target)
    assert result.added_tokens == target * 4_194_304
    assert result.bracket == bracket
    assert result.upper_weight == weight
    assert result.change_262k["G64"].value == pytest.approx(expected - 0.0002)
    assert result.equal_budget.estimated
    assert result.equal_budget.change_65k["full"].value == pytest.approx(-2 * expected)
    assert result.equal_budget.change_65k["4k"].low < result.equal_budget.change_65k["4k"].high
    for k, delta in {"4k": 0.0003, "64k": -0.0004, "full": -0.0002, "G4": 0.0005, "G64": -0.0002}.items():
        contrast = result.equal_budget.final_262k_minus_65k[k]
        assert (contrast.value, contrast.low, contrast.high) == pytest.approx((delta,) * 3, abs=1e-14)
    assert set(result.observed) == {t for t in observed if t <= bracket[1]}
    for t, control in result.observed.items():
        assert control.final_262k_minus_65k["G4"].value == pytest.approx(3 * (expected - observed[t]) + 0.0005)
    if size == "d2048":
        assert result.extra_512.added_updates == 512
        assert result.extra_512.final_262k_minus_65k["full"].value == pytest.approx(0.0978)


def test_exact_control_uses_neither_interpolation_nor_later_pilot_data(tmp_path, books):
    panel, save = books
    save("d1536", 0, 0)
    save("d1536", 128, 0.003)
    save("d1536", 128, 0.004, switch=True)
    save("d1536", 754, 0, switch=True).write_text("sealed")
    result = compare(tmp_path, panel, "d1536", 128)
    assert not result.equal_budget.estimated and result.upper_weight is None
    assert result.equal_budget.final_262k_minus_65k["full"].value == pytest.approx(-0.0022)
    assert result.budget.origin_65k == 1664
    assert (result.budget.decay_steps_65k, result.budget.decay_steps_262k) == (30_864, 31_618)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("d3b77102", "8d8ebbf4"),
        ("step-225140", "step-225139"),
        ('"qk": 1.48', '"qk": 1.66'),
        ('"prompt_hash": "', '"prompt_hash": "wrong'),
        ('"n_tokens": 1', '"n_tokens": 3'),
    ],
)
def test_65k_counterfactual_requires_exact_continuation_settings_and_matching_targets(tmp_path, books, old, new):
    panel, save = books
    save("d2048", 0, 0)
    upper = save("d2048", 256, 0.003)
    save("d2048", 512, 0.007)
    save("d2048", 128, 0.001, switch=True)
    upper.write_text(upper.read_text().replace(old, new))
    with pytest.raises(ValueError):
        compare(tmp_path, panel, "d2048", 128)


@pytest.mark.parametrize(
    ("size", "target", "steps", "bracket"),
    [
        ("d768", 95, 246.661338758113, (128, 256)),
        ("d1024", 64, 169.722209228507, (0, 256)),
        ("d1024", 128, 339.444418457015, (256, 384)),
        ("d1536", 128, 327.248134504581, (128, 384)),
        ("d1536", 256, 654.496269009162, (640, 896)),
        ("d2048", 128, 305.439814269612, (256, 512)),
    ],
)
def test_grug_active_flop_match_uses_only_enclosing_saves_and_keeps_paired_noise(
    tmp_path, books, size, target, steps, bracket
):
    # Reference update counts from pricing whole 64-row and 16-row training batches.
    panel, save = books
    for t in {0, *bracket}:
        save(size, t, t / 100_000)
    save(size, target, steps / 100_000, switch=True)
    result = compare(tmp_path, panel, size, target, match_flops=True)
    assert result.bracket == bracket
    assert result.equal_budget.added_updates == pytest.approx(steps, rel=1e-13)
    assert result.cost.flops_per_update_65k * steps == pytest.approx(
        result.cost.flops_per_update_262k * target, rel=1e-13
    )
    contrast = result.equal_budget.final_262k_minus_65k["G64"]
    assert (contrast.low, contrast.high) == pytest.approx((-0.0002, -0.0002), abs=1e-14)
    if size == "d1024" and target == 128:
        # u896 cannot belong to the u768 parent even when the update count matches.
        path = tmp_path / "cg169-b262-d1024-65dir-u896-a.jsonl"
        path.write_text(path.read_text().replace(EXTENSIONS[size], RUNS[size]))
        with pytest.raises(ValueError):
            compare(tmp_path, panel, size, target, match_flops=True)


@pytest.mark.parametrize("size,target", [("d1024", 254), ("d1536", 512), ("d1536", 754)])
def test_out_of_support_flop_targets_are_unavailable_without_reading_scores(tmp_path, books, size, target):
    panel, _ = books
    result = compare(tmp_path, panel, size, target, match_flops=True)
    assert result.status == "unavailable" and result.equal_budget is None
    assert result.cost.equivalent_65k_updates > result.cost.max_65k_updates


def test_supplied_time_supports_a_fractional_stop_and_exact_restart_save_but_no_extrapolation(tmp_path, books):
    panel, save = books
    save("d1024", 0, 0)
    save("d1024", 384, 0.003)
    save("d1024", 512, 0.0158)
    save("d1024", 128, 0.00945, switch=True)
    args = (tmp_path, panel, "d1024", 128)
    result = compare(*args, equivalent_65k_updates=448.5)
    assert result.bracket == (384, 512)
    assert result.equal_budget.change_65k["4k"].value == pytest.approx(0.00945)
    assert result.equal_budget.final_262k_minus_65k["full"].value == pytest.approx(-0.0002)
    exact = compare(*args, equivalent_65k_updates=512)
    assert not exact.equal_budget.estimated and set(exact.observed) == {512}
    for invalid in (512.01, -1, float("nan")):
        with pytest.raises(ValueError):
            compare(*args, equivalent_65k_updates=invalid)
