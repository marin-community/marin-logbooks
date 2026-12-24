# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pytest

from .direct_262 import BUDGETS, DIRECT_END, PILOTS, SAVES, STAGED_END, fit
from .matched_exposure import CONTINUATION, DEFAULT
from .testing_policy import ordinary_panel
from .train import D2048_65K_NAME, DIRECT_65K


@pytest.fixture
def archive(tmp_path):
    caps = {key: [1] for key in ("4k", "64k", "full")}
    raw, corpus = ordinary_panel(tmp_path, [("book", "a", "x", caps), ("book", "b", "yé", caps)])

    def save(size, t, *, staged=False, effect=0.0):
        parent, start = DIRECT_65K[size]
        key = "ih" if staged else "dir"
        run = PILOTS[size] if t else parent.removeprefix("grug/")
        if staged:
            run = {0: D2048_65K_NAME.removeprefix("grug/"), 32: DEFAULT, 64: CONTINUATION, 128: CONTINUATION}.get(
                t, STAGED_END
            )
        elif size == "d2048" and t > 128:
            run = DIRECT_END
        label = f"262x16{key}-u{t}" if t else f"65{key}"
        path = tmp_path / f"cg169-b262-{size}-{label}-a.jsonl"
        # The intercept varies by width. The log response is a function of
        # phase fraction, so transferring raw updates misses from the parent.
        x = math.log(t / BUDGETS[size]) if t else -8
        loss = {"4k": 0.83, "64k": 0.81, "full": 0.78 - 0.004 * x + effect}
        with path.open("w") as out:
            for line in raw.read_text().splitlines():
                row = json.loads(line)
                n = row["n_bytes"]
                row.update(
                    bits=n * (loss[row["condition"]] + 0.02 * n + 10 / BUDGETS[size] + 0.03 * staged),
                    checkpoint=f"root/grug/{run}/2026.12.23/checkpoints/step-{start+t}",
                    size=size,
                    stage="ctx262k",
                    qk=1.48,
                    log_scaling_n_floor=16384,
                    log_scaling_alpha=0.2,
                    log_scaling_power=1.0,
                )
                out.write(json.dumps(row) + "\n")
        return path

    for t in (0, *SAVES["d768"]):
        save("d768", t)
    return corpus, save


def test_direct_from_parent_and_pilot_do_not_use_held_out_scores(tmp_path, archive):
    corpus, save = archive
    save("d1024", 0)
    blind = list(fit(tmp_path, corpus, "d1024", 0))
    for t in (2, 4, 8, 16):
        save("d1024", t)
    revealed = list(fit(tmp_path, corpus, "d1024", 0, (16,)))
    assert [r.forecast for r in revealed] == [r.forecast for r in blind]
    effects = {r.method: r for r in revealed if r.target == 16}
    assert effects["fraction"].max_error.high < 1e-12
    assert effects["steps"].error["full"].value == pytest.approx(-0.004 * math.log(254 / 95))
    assert effects["fraction"].actual["full"].high > effects["fraction"].actual["full"].low

    save("d1024", 16, effect=0.003)
    pilot = {r.method: r for r in fit(tmp_path, corpus, "d1024", 8, (16,)) if r.target == 16}
    assert pilot["log"].error["G64"].low == pytest.approx(0.003)
    assert pilot["fraction"].error["full"].high == pytest.approx(-0.003)
    assert pilot["blend"].forecast["G4"].value == pytest.approx(
        (pilot["fraction"].forecast["G4"].value + pilot["inverse_root"].forecast["G4"].value) / 2
    )


def test_staged_trajectory_and_direct_parent_with_the_same_absolute_step(tmp_path, archive):
    corpus, save = archive
    for size in ("d1024", "d1536"):
        for t in (0, *SAVES[size]):
            save(size, t)
    for t in (0, 32, 64, 128, 1833):
        save("d2048", t, staged=True)
    latest = {r.method: r for r in fit(tmp_path, corpus, "staged", 128, (1833,)) if r.target == 1833}
    assert latest["fraction"].max_error.high < 1e-12
    assert "steps" not in latest
    assert latest["fraction"].donors["d1536"][1] == 754

    direct = save("d2048", 0)
    save("d2048", 128)
    result = {r.method: r for r in fit(tmp_path, corpus, "d2048", 0, (128,)) if r.target == 128}
    assert result["staged"].max_error.high < 1e-12
    direct.write_bytes(save("d2048", 0, staged=True).read_bytes())
    with pytest.raises(ValueError, match="65K parent"):
        list(fit(tmp_path, corpus, "d2048", 0))


@pytest.mark.parametrize("origin", [0, 128])
def test_direct_long_forecasts_require_only_the_selected_direct_prefix_and_smaller_donors(tmp_path, archive, origin):
    corpus, save = archive
    for size in ("d1024", "d1536"):
        for t in SAVES[size] if origin else (0, *SAVES[size]):
            save(size, t)
    for t in (32, 64, 128) if origin else (0,):
        save("d2048", t)

    blind = list(fit(tmp_path, corpus, "direct-long", origin))
    assert {r.target for r in blind} == {256, 512, 1024, 1833}
    assert all(r.actual is None and r.method != "staged" for r in blind)
    assert {d for r in blind for d in r.donors} == {"d768", "d1024", "d1536"}

    # There are no staged scores, and other direct targets are still absent.
    last = save("d2048", 1833, effect=0.003)
    checked = list(fit(tmp_path, corpus, "direct-long", origin, (1833,)))
    assert [r.forecast for r in checked] == [r.forecast for r in blind]
    final = {r.method: r for r in checked if r.actual is not None}
    assert final["fraction"].error["full"].low == pytest.approx(-0.003)
    assert final["nearest"].error["G64"].high == pytest.approx(0.003)
    assert final["nearest"].donors == {"d1536": (origin * 754 / 1833, 754)}
    if origin:
        assert final["blend"].forecast["G4"].value == pytest.approx(
            (final["inverse_root"].forecast["G4"].value + final["fraction"].forecast["G4"].value) / 2
        )
    last.write_bytes(save("d2048", 1833, staged=True).read_bytes())
    with pytest.raises(ValueError, match="262K pilot"):
        list(fit(tmp_path, corpus, "direct-long", origin, (1833,)))


@pytest.mark.parametrize("origin", [0, 128])
def test_direct_long_rejects_a_staged_handoff_at_the_same_absolute_step(tmp_path, archive, origin):
    corpus, save = archive
    for t in (32, 64, 128) if origin else (0,):
        save("d2048", t)
    save("d2048", origin).write_bytes(save("d2048", origin, staged=True).read_bytes())
    with pytest.raises(ValueError, match="262K pilot" if origin else "65K parent"):
        list(fit(tmp_path, corpus, "direct-long", origin))
