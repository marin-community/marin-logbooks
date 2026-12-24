# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from .corpus import Example
from .direct_262 import DIRECT_END, PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .late_exchange import fit
from .long_agents import write_panel
from .measure import Trial, _record
from .pool_audit import overlap_digest
from .prefix_swap import _key, _manifest, blocks
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .train import DIRECT_65K


def _metadata(size, t):
    parent, start = DIRECT_65K[size]
    if t == 0:
        return {"checkpoint": _checkpoint(parent, start)}
    offsets = {
        64: (8, 16, 32, 64),
        254: (32, 64, 128, 254),
        754: (128, 256, 512, 754),
        512: (64, 128, 256, 512),
        1024: (128, 256, 512, 1024),
        1833: (256, 512, 1024, 1833),
    }
    endpoints = []
    for i in offsets[t]:
        pilot = DIRECT_END if size == "d2048" and i >= 256 else PILOTS[size]
        endpoints.append(Endpoint(_checkpoint("grug/" + pilot, start + i), f"hash-{i}", "master_params"))
    return TemporalMean(tuple(endpoints)).metadata()


def _levels(size, t, unit):
    if t == 0:
        benefit, cost = 2, 3
    else:
        # D2048 changes slope at 512 to exactly match the average smaller-width slope.
        slope = {"d1024": (0.4, 0.2), "d1536": (0.8, -0.4), "d2048": (0.2, -0.3)}
        n = math.log2(t / 64)
        late = max(0, n - 3) if size == "d2048" else 0
        benefit, cost = [4, 2] + np.array(slope[size]) * (n - late) + np.array([0.6, -0.1]) * late
    return {"64k": 1, "full": 1 + unit * (cost - benefit), "swapped": 1 + unit * cost}


def _archive(root, group, origin):
    panels, templates, excluded = {}, {}, None
    for tag in GROUPS[group]:
        source = PANELS[tag][0]
        unit = "é" if source == "code" else "a"
        docs = [Example(source, uid, {"64k": "X"}, unit) for uid in "abcd"]
        lengths = {_key(ex): 1 for ex in docs}
        pairs = list(blocks(docs, lengths))
        scales = {}
        for i, pair in enumerate(pairs):
            for j, ex in enumerate(pair):
                tail = "é" * 2048 + ("!" if i and j else "") + "X"
                ex.prompts["full"] = ex.uid + tail
                scales[ex.uid] = (i + 1) * len(unit.encode()) / 1000
        original = root / f"m169-{tag}-v1.jsonl.gz"
        panels[tag] = Panel(original, write_panel(original, docs))
        if tag == "project262":
            excluded = overlap_digest(panels[tag].sha256, pairs[1][0].uid)
        for pair in pairs:
            for j, ex in enumerate(pair):
                ex.prompts["swapped"] = pair[j - 1].uid + ex.prompts["full"][1:]
        digest = write_panel(root / f"m169-{tag}-m64-marin.jsonl.gz", docs)
        (root / f"m169-{tag}-pairs64.json").write_text(json.dumps(_manifest(pairs, "64k", lengths)))
        templates[tag] = docs, scales, digest

    def save(size, t):
        label = f"262x16dirmean-u{t}" if t else "65dir"
        meta = _metadata(size, t)
        for tag, (docs, scales, digest) in templates.items():
            for prefix, caps in (("", ("64k", "full")), ("m64", ("swapped",))):
                path = root / f"cg169-{prefix}{tag}-{size}-{label}-a.jsonl"
                with path.open("w") as stream:
                    for ex in reversed(docs) if prefix else docs:
                        levels = _levels(size, t, scales[ex.uid])
                        for cap in caps:
                            trial = Trial(ex, cap, [0] if cap == "64k" else [1, 0], [2])
                            logps = -np.array([levels[cap]]) * len(ex.target.encode()) * math.log(2)
                            row = _record(trial, logps, None, token_losses=False)
                            row.update(
                                **meta,
                                dataset_hash=digest if prefix else panels[tag].sha256,
                                stage="ctx262k",
                                size=size,
                                qk=1.48,
                                log_scaling_n_floor=16384,
                                log_scaling_alpha=0.2,
                                log_scaling_power=1,
                            )
                            stream.write(json.dumps(row) + "\n")

    for size, steps in (("d1024", (64, 254)), ("d1536", (64, 754)), ("d2048", (0, 64, origin))):
        for t in steps:
            save(size, t)
    return panels, save, excluded


@pytest.mark.parametrize(
    ("group", "origin", "target"), [("cross", 512, 1024), ("fresh", 512, 1833), ("cross", 1024, 1833)]
)
def test_rolling_forecasts_open_only_one_target_and_recover_two_signed_components(tmp_path, group, origin, target):
    panels, save, skip = _archive(tmp_path, group, origin)
    args = tmp_path, panels, origin, target
    frozen = fit(*args, exclude_overlap=skip)
    save("d2048", target)
    verified = fit(*args, verify=True, exclude_overlap=skip)
    json.dumps(asdict(verified), allow_nan=False)
    span = math.log2(target / origin)
    # Exclusion removes both members of the second project pair. Projects have
    # twice the bytes of books and the two domains still receive equal weight.
    expected = 0.00175 if group == "cross" else 0.00225
    assert verified.primary["code"].documents == (2 if group == "cross" else 4)
    assert verified.pairs_4096["book_code"].documents == 4
    for domain, unit in (("book", 0.0015), ("book_code", expected)):
        before, after = frozen.primary[domain], verified.primary[domain]
        assert before.forecast and after.forecast
        assert not before.forecast.error and "target" not in before.levels
        assert before.forecast.prediction == after.forecast.prediction
        assert after.per_doubling["own"]["benefit"].value == pytest.approx(unit * (0.2 if origin == 512 else 0.3))
        assert after.per_doubling["primary"]["distractor_cost"].value == pytest.approx(-0.1 * unit)
        observed = after.changes["target_minus_origin"]
        assert observed.true_benefit.value == pytest.approx(0.6 * unit * span)
        assert observed.less_distraction.value == pytest.approx(0.1 * unit * span)
        assert after.changes["target_minus_parent"].gain.value == pytest.approx(
            (4.5 + 0.7 * math.log2(target / 512)) * unit
        )
        assert after.forecast.error["hold"]["gain"].value == pytest.approx(-0.7 * unit * span)
        assert after.forecast.max_absolute_error["primary"].high < 1e-14
        assert after.absolute_error_minus_hold["primary"]["benefit"].high < 0
    tight = verified.pairs_4096["book_code"].changes["target_minus_origin"]
    assert tight.gain.value == pytest.approx(0.0015 * 0.7 * span)
    assert tight.true_benefit.low == tight.true_benefit.high


def test_wrong_window_is_sealed_until_verify_and_fresh_rejects_project_exclusion(tmp_path):
    panels, save, _ = _archive(tmp_path, "fresh", 512)
    save("d2048", 1024)
    path = tmp_path / "cg169-m64fresh262-d2048-262x16dirmean-u1024-a.jsonl"
    rows = [dict(json.loads(line), **_metadata("d2048", 512)) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = tmp_path, panels, 512, 1024
    assert not fit(*args).primary["code"].absolute_error_minus_hold
    with pytest.raises(ValueError, match="Mixed checkpoint"):
        fit(*args, verify=True)
    with pytest.raises(ValueError, match="cross panel"):
        fit(*args, exclude_overlap="unrelated")
