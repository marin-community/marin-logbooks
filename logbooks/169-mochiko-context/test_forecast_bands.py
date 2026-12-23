# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .budget_scorecard import PILOTS
from .corpus import Example
from .forecast_bands import forecast, replay
from .forecast_risk import CONTINUATIONS
from .long_agents import write_panel
from .prefix_swap import _hash
from .schedule_end import ENDPOINTS
from .train import D2048_65K_NAME


@pytest.fixture
def panel(tmp_path):
    prompts = {"4k": "recent", "full": "older recent"}
    docs = [Example(source, str(n), prompts, "y" * n) for source, n in (("book", 1), ("book", 3), ("code", 8))]
    path = tmp_path / "panel.gz"
    digest = write_panel(path, docs)
    child = {parent: run for run, parent in CONTINUATIONS.items()}
    # At steps 8, 32, 64, 128, 256 and 512 respectively.
    trajectories = {
        "d512": (5083, [0, 0, 0, 0]),
        "d768": (14769, [0, 0, 2, 3, 4, 6]),
        "d1024": (39512, [0, 1, 4, 6, 10, 18]),
        "d1536": (117386, [0, 0, 0, 3, 15, 16]),
        "d2048": (222836, [0, 0, 0, 7, 9, 10]),
    }
    for size, (start, changes) in trajectories.items():
        for arm in ("4", "16", "16g"):
            if size == "d1536" and arm == "16g":
                continue
            tag = "4f" if (size, arm) == ("d512", "4") else arm
            values = changes
            if arm == "16g" and size in ("d1024", "d2048"):
                values = [*changes, 24 if size == "d1024" else 15]
            for t, delta in zip((8, 32, 64, 128, 256, 512, 1024)[: len(values)], values, strict=True):
                run = PILOTS[size, arm]
                if size == "d2048" and t == 1024:
                    run = D2048_65K_NAME.removeprefix("grug/")
                elif size == "d768" and t == 512:
                    run = ENDPOINTS[size, arm]
                elif t > 128 and "-128-" in run:
                    run = child[run]
                with (tmp_path / f"cg169-p65-{size}-65x{tag}-u{t}-a.jsonl").open("w") as stream:
                    for doc in docs:
                        n = len(doc.target)
                        # Domain means after pooling bytes are 3 and 1.
                        # Short/full slopes are (2,3) on 4x and (4,1) on 16x.
                        short = {1: 0, 3: 4, 8: 1}[n] * (1 if arm == "4" else 2)
                        full = 3 if arm == "4" else 1
                        for cap, slope in (("4k", short), ("full", full)):
                            row = dict(
                                size=size,
                                stage="ctx65k",
                                checkpoint=f"root/{run}/v/checkpoints/step-{start + t}",
                                dataset_hash=digest,
                                source=doc.source,
                                uid=doc.uid,
                                target_hash=_hash(doc.target),
                                prompt_hash=_hash(prompts[cap]),
                                condition=cap,
                                n_tokens=n,
                                n_bytes=n,
                                bits=n * (1 + delta * slope / 1024),
                                greedy_exact=None,
                                needles=None,
                                distance=None,
                            )
                            if arm == "16g":
                                row.update(
                                    qk=1.48, log_scaling_n_floor=16384, log_scaling_alpha=0.2, log_scaling_power=1.0
                                )
                            stream.write(json.dumps(row) + "\n")
    return path


def test_empirical_bands_use_one_smaller_width_error_per_horizon_and_the_worst_matched_arm(tmp_path, panel):
    reports = {(r.origin, r.target, r.method): r for r in replay(tmp_path, panel) if r.width == "d2048"}
    early = reports[128, 256, "increment"]
    late = reports[256, 512, "increment"]
    long = reports[128, 512, "increment"]
    # Earlier 64->128 increments are 0,1,2,3, whereas 32->128 gives 0,3,5,3.
    slopes = {"short": 4, "full": 3, "gain": 3}
    assert early.half_width == {k: s / 1024 for k, s in slopes.items()}
    assert long.half_width == {k: 3 * s / 1024 for k, s in slopes.items()}
    # The two-point inverse-root line predicts 1.5 for d1024. Blending with
    # the d768 transfer of 4 gives 2.75 against 6, the worst historical miss.
    assert reports[128, 512, "blend"].half_width == {k: 3.25 * s / 1024 for k, s in slopes.items()}
    assert [(c.width, c.origin, c.target) for c in late.calibration] == [
        ("d768", 64, 128),
        ("d1024", 128, 256),
        ("d1536", 128, 256),
    ]
    # d1536 changed by 12 vs its donor's 4. d2048's own earlier miss of 10 cannot enter the radius.
    assert late.half_width == {k: 8 * s / 1024 for k, s in slopes.items()}
    assert late.all_arms_inside == {k: True for k in slopes}
    assert long.all_arms_inside == {k: False for k in slopes}
    gain = long.by_arm["16"]["gain"]
    # d2048 level 7 plus d1536 increment 13, against 10 observed.
    assert (gain.low, gain.forecast, gain.high, gain.actual) == (51 / 1024, 60 / 1024, 69 / 1024, 30 / 1024)
    assert long.by_arm["4"]["gain"].forecast == -20 / 1024


def test_frozen_forecast_ignores_unseen_recipient_larger_rungs_and_future_calibration_data(tmp_path, panel):
    verified = forecast(tmp_path, panel, "d1536", 128, 512, verify=True)
    for width, t in (("d1536", 256), ("d1536", 512), ("d2048", 8), ("d768", 256)):
        (tmp_path / f"cg169-p65-{width}-65x4-u{t}-a.jsonl").write_text("sealed")
    frozen = forecast(tmp_path, panel, "d1536", 128, 512)
    for before, after in zip(frozen, verified, strict=True):
        assert before.calibration == after.calibration
        assert before.all_arms_inside is None
        band = before.by_arm["4"]["full"]
        assert band.actual is None
        assert band.forecast == after.by_arm["4"]["full"].forecast

    # The completed donor's endpoint can inform the center alone.
    donor = tmp_path / "cg169-p65-d1024-65x4-u512-a.jsonl"
    rows = [json.loads(line) for line in donor.read_text().splitlines()]
    for row in rows:
        row["bits"] += row["n_bytes"] / 4
    donor.write_text("".join(json.dumps(r) + "\n" for r in rows))
    shifted = forecast(tmp_path, panel, "d1536", 128, 512)
    for before, after in zip(frozen, shifted, strict=True):
        assert before.calibration == after.calibration
        change = after.by_arm["4"]["full"].forecast - before.by_arm["4"]["full"].forecast
        assert change == pytest.approx({"hold": 0, "increment": 0.25, "blend": 0.125}[before.method])


def test_longer_growing_pilot_uses_the_nearest_matching_donor_and_verified_continuation(tmp_path, panel):
    results = forecast(tmp_path, panel, "d2048", 512, 1024, design="growing", verify=True)
    transfer = next(r for r in results if r.method == "increment")
    assert [(c.width, c.target) for c in transfer.calibration] == [("d768", 128), ("d1024", 512)]
    assert transfer.donor == "d1024"
    # Transfer d1024's +6 onto 10, compared with 15 in the resumed checkpoint.
    gain = transfer.by_arm["16g"]["gain"]
    assert (gain.forecast, gain.actual) == (48 / 1024, 45 / 1024)
