# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from .corpus import Example
from .direct_262 import BUDGETS, DIRECT_END, PILOTS
from .direct_transfer import Panel
from .exchange_scaling import _predict, fit
from .interpolate import Endpoint
from .long_agents import write_panel
from .pool_audit import overlap_digest
from .prefix_swap import _hash, _key, _manifest, blocks
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .train import DIRECT_65K

ENDS = {
    "d768": (16, 32, 64, 95),
    "d1024": (32, 64, 128, 254),
    "d1536": (128, 256, 512, 754),
    "d2048": (256, 512, 1024, 1833),
}


def _archive(root, recipient):
    panels, groups, scales, swap_hashes = {}, {}, {}, {}
    for tag in GROUPS["cross"]:
        source = PANELS[tag][0]
        unit = "é" if source == "code" else "z"
        docs = [Example(source, c, {"64k": "z"}, unit) for c in "abcdefg"]
        lengths = {_key(ex): 1 for ex in docs}
        pairs = list(blocks(docs, lengths))
        close = next(g for g in pairs if len(g) == 2)
        scales[tag] = {}
        for group in pairs:
            for i, ex in enumerate(group):
                # One direction of each pair has either 4096 or 4097 shared bytes.
                bridge = ""
                if len(group) == 2:
                    group[i] = replace(ex, target=unit * (1 + 2 * i))
                    if not i:
                        bridge = "é" * 2048 + ("" if group == close else "!")
                ex.prompts["full"] = ex.uid + bridge + "z"
                scales[tag][ex.uid] = (1 + 2 * i) if group == close else (4 if len(group) == 3 else 2)
        docs = [ex for group in pairs for ex in group]
        original = root / f"m169-{tag}-v1.jsonl.gz"
        panels[tag] = Panel(original, write_panel(original, docs))
        groups[tag] = pairs
        for group in pairs:
            for i, ex in enumerate(group):
                ex.prompts["swapped"] = group[i - 1].uid + ex.prompts["full"][1:]
        swap_hashes[tag] = write_panel(root / f"m169-{tag}-m64-marin.jsonl.gz", docs)
        (root / f"m169-{tag}-pairs64.json").write_text(json.dumps(_manifest(pairs, "64k", lengths)))

    def save(size, t, *, replace_shared=False):
        parent, start = DIRECT_65K[size]
        label = "65dir"
        meta = {"checkpoint": _checkpoint(parent, start)}
        end = t == BUDGETS[size]
        if t:
            label = f"262x16dirmean-u{t}"
            run = DIRECT_END if size == "d2048" and end else PILOTS[size]
            sources = []
            for u in ENDS[size] if end else (8, 16, 32, 64):
                path = _checkpoint("grug/" + run, start + u)
                sources.append(Endpoint(path, "other" if replace_shared else str(u), "master_params"))
            meta = TemporalMean(tuple(sources)).metadata()
        for tag, pairs in groups.items():
            code = tag == "project262"
            start_cost, end_cost = {
                "d768": (2, 1),
                "d1024": (6, 5 if code else 0),
                "d1536": (4, 3) if code else (8, 1),
                "d2048": (3, 2),
            }[size]
            benefit = 20 + ({"d768": 1, "d1024": 2}.get(size, 0) if end else 0)
            cost = end_cost if end else start_cost + (2 if not t else 0)
            for swapped in (False, True):
                path = root / f"cg169-{'m64' if swapped else ''}{tag}-{size}-{label}-a.jsonl"
                with path.open("w") as stream:
                    for group in reversed(pairs) if swapped else pairs:
                        for ex in group:
                            n = len(ex.target.encode())
                            scale = scales[tag][ex.uid] / 1000
                            levels = {"64k": 1, "full": 1 + scale * (cost - benefit), "swapped": 1 + scale * cost}
                            for cap in ("swapped",) if swapped else ("64k", "full"):
                                row = dict(
                                    **meta,
                                    source=ex.source,
                                    uid=ex.uid,
                                    condition=cap,
                                    dataset_hash=swap_hashes[tag] if swapped else panels[tag].sha256,
                                    target_hash=_hash(ex.target),
                                    prompt_hash=_hash(ex.prompts[cap]),
                                    prompt_tokens=1 if cap == "64k" else 2,
                                    n_bytes=n,
                                    n_tokens=1,
                                    bits=n * levels[cap],
                                    size=size,
                                    stage="ctx262k",
                                    qk=1.48,
                                    log_scaling_n_floor=16384,
                                    log_scaling_alpha=0.2,
                                    log_scaling_power=1.0,
                                )
                                stream.write(json.dumps(row) + "\n")

    for size, end in BUDGETS.items():
        save(size, 0)
        save(size, 64)
        if size == recipient:
            break
        save(size, end)
    return panels, save, groups


def test_domain_recovery_freezes_before_endpoint_and_pairs_whole_rotations(tmp_path):
    panels, save, _ = _archive(tmp_path, "d1536")
    frozen = fit(tmp_path, panels, "d1536")
    save("d1536", 754)
    checked = fit(tmp_path, panels, "d1536", verify=True)
    json.dumps(asdict(checked), allow_nan=False)
    # The two pairs contribute 4 bytes each, the trio 3. Code has twice as many bytes.
    for key, unit, counts in (("primary", 0.001 * 30 / 11, (14, 4, 2)), ("pairs_4096", 0.0025, (4, 2, 0))):
        data = getattr(checked, key)
        assert data.recovery_fraction["book"].value == pytest.approx(7 / 8)
        assert data.recovery_fraction["code"].value == pytest.approx(2 / 8)
        domain = data.domains["book_code"]
        assert (domain.documents, domain.pairs, domain.trios) == counts
        before = getattr(frozen, key).domains["book_code"]
        assert before.forecast is not None and not before.forecast.error
        assert domain.forecast is not None and domain.forecast.prediction == before.forecast.prediction
        expected = {"primary": 18, "hold": 14, "mean": 17.75}
        for method, gain in expected.items():
            assert domain.forecast.prediction[method]["gain"].value == pytest.approx(gain * unit)
        # Only paired resampling of the same exchange blocks preserves the exact transfer.
        assert domain.forecast.max_absolute_error["primary"].high < 1e-14
        assert domain.forecast.error["mean"]["gain"].value == pytest.approx(-0.25 * unit)
        measured = domain.observations["d1536"]
        delta = measured.endpoint_minus_64
        assert delta is not None and measured.endpoint_minus_parent is not None
        assert delta.gain.value == pytest.approx(4 * unit)
        assert delta.true_benefit.value == pytest.approx(0, abs=1e-14)
        assert delta.less_distraction.value == pytest.approx(4 * unit)
        assert measured.endpoint_minus_parent.gain.value == pytest.approx(6 * unit)
    # With only one qualifying pair per source every sensitivity draw is identical.
    single = checked.pairs_4096.domains["book"].observations["d768"].at_64["benefit"]
    assert single.low == single.value == single.high


def test_signed_cost_nonpositive_and_clipped_recovery():
    def rows(costs):
        cost = np.asarray(costs, dtype=float)
        return np.column_stack((np.ones_like(cost), 1 + cost - 0.1, 1 + cost))

    samples = {
        ("d768", 64): rows([-0.5, 0, 1, 2, 2]),
        ("d768", 95): rows([-1, -0.5, -1, 3, 1]),
        ("d1024", 64): rows([0.125, 0.125, -0.125, 0.125, 0.125]),
    }
    pred, _ = _predict(samples, ("d768",), "d1024")
    # Negative recipient costs keep their sign, even with complete donor recovery.
    np.testing.assert_allclose(pred["primary"][:, 1], [0.125, 0.125, 0, 0.125, 0.0625], atol=1e-14)


def test_d768_descriptive_only_and_changed_manifest_rejected(tmp_path):
    panels, save, _ = _archive(tmp_path, "d768")
    save("d768", 95)
    checked = fit(tmp_path, panels, "d768", verify=True)
    domain = checked.primary.domains["book_code"]
    assert domain.forecast is None
    assert domain.observations["d768"].endpoint_minus_64 is not None
    save("d768", 95, replace_shared=True)
    with pytest.raises(ValueError, match="manifest"):
        fit(tmp_path, panels, "d768", verify=True)


def test_d2048_endpoint_is_sealed_and_overlap_excludes_all_three_partners(tmp_path):
    panels, save, groups = _archive(tmp_path, "d2048")
    trio = next(g for g in groups["project262"] if len(g) == 3)
    skip = overlap_digest(panels["project262"].sha256, trio[0].uid)
    save("d2048", 1833)
    checked = fit(tmp_path, panels, "d2048", verify=True, exclude_overlap=skip)
    assert checked.primary.domains["code"].documents == 4
    assert checked.primary.domains["code"].trios == 0
    path = tmp_path / "cg169-m64project262-d2048-262x16dirmean-u1833-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["uid"] == trio[0].uid:
            row["prompt_hash"] = "wrong"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    frozen = fit(tmp_path, panels, "d2048", exclude_overlap=skip)
    assert frozen.primary.domains["book"].observations["d2048"].endpoint is None
    with pytest.raises(ValueError, match="Prompt or target mismatch"):
        fit(tmp_path, panels, "d2048", verify=True, exclude_overlap=skip)
