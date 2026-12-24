# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np
import pytest

from .corpus import Example
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_agents import write_panel
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .prefix_swap import _hash, _key, _manifest, blocks
from .repeat_262 import PANELS
from .split_plan import FRACTIONAL_CUT, FRACTIONAL_MATCHED, FRACTIONAL_SPLIT, FRACTIONAL_TARGETS, fractional_steps
from .switch_history import _panel, _project, main
from .temporal_mean import TemporalMean


def _draws(cost, change):
    # Layout is arm, domain, draw, condition. Keep the full-vs-cut
    # swapped and full shifts identical, so only distraction changes.
    x = np.ones((3, 2, 3, 3), dtype=float)
    x[0, :, :, 2] += cost
    x[1, :, :, 1:] -= np.asarray(change)[..., None]
    return x


def test_domain_slopes_and_calibration_resampling_are_separate_from_replication():
    costs = [[1, 1, 1], [2, 2, 2]]
    first = _draws(costs, [[0.2, 0.4, 0.1], [0.1, 0.3, 0.2]])
    second = _draws([[3] * 3, [1] * 3], [[0.1, 0.2, 0.5], [0.8, 0.3, 0.8]])
    held = _draws([[4] * 3, [2] * 3], [[0.2] * 3, [0.4] * 3])
    donors = [first, second]
    slopes, before = _project(donors, held[:1], fresh=False)
    assert slopes["book"].value == pytest.approx(0.05)
    assert slopes["code"].value == pytest.approx(0.2)
    overall = before["book_code"]
    assert overall.effect is None
    assert overall.prediction["cost"].value == pytest.approx(0.3)
    assert overall.prediction["mean"].value == pytest.approx(0.3)
    assert overall.prediction["cost"].high > 0.3
    _, verified = _project(donors, held, fresh=False)
    assert verified["book_code"].prediction == overall.prediction
    assert verified["code"].effect.true_benefit.value == pytest.approx(0)
    assert verified["book_code"].effect.fraction_at_least_half == 1
    _, fresh = _project(donors, held, fresh=True)
    assert fresh["book_code"].prediction["cost"].high == pytest.approx(0.3)
    assert fresh["book_code"].absolute_error["cost"].high == pytest.approx(0, abs=1e-14)
    assert fresh["book_code"].absolute_error["zero"].high == pytest.approx(0.3)


def _panel_files(root: Path, *, mismatch=False, tag="project262", sensitivity=False) -> Panel:
    source = PANELS[tag][0]
    docs = [Example(source, c, dict.fromkeys(HISTORY_GRID, "z"), "ø") for c in ("abcdefg" if sensitivity else "abcd")]
    lengths = {_key(ex): 1 for ex in docs}
    pairs = list(blocks(docs, lengths))
    scale = dict.fromkeys((ex.uid for ex in docs), 1)
    first_pair = next(g for g in pairs if len(g) == 2)
    for group in pairs:
        for i, ex in enumerate(group):
            # One pair has a 4097-byte suffix in one direction. The other is exactly at the limit.
            bridge = ""
            if sensitivity and len(group) == 2 and i == 0:
                bridge = "é" * 2048 + ("!" if group == first_pair else "")
            if sensitivity and (len(group) == 3 or group == first_pair):
                scale[ex.uid] = 3
            ex.prompts["full"] = ex.uid + bridge + "z"
    original = root / f"m169-{tag}-v1.jsonl.gz"
    original_hash = write_panel(original, docs)
    for group in pairs:
        for i, ex in enumerate(group):
            ex.prompts["swapped"] = group[i - 1].uid + ex.prompts["full"][1:]
    plan = _manifest(pairs, "64k", lengths)
    (root / f"m169-{tag}-pairs64.json").write_text(json.dumps(plan))
    digest = write_panel(root / f"m169-{tag}-m64-marin.jsonl.gz", docs)

    def endpoint(pilot, u, version="good"):
        checkpoint = f"s3://marin-us-east-02a/marin/grug/{pilot}/2026.12.23/checkpoints/step-{u}"
        return Endpoint(checkpoint, f"version-{version}-{u}", "master_params")

    def save(size, label, meta, effect):
        for swap in (False, True):
            path = root / f"cg169-{'m64' if swap else ''}{tag}-{size}-{label}-a.jsonl"
            with path.open("w") as stream:
                for ex in reversed(docs) if swap else docs:
                    for condition in (("swapped",) if swap else HISTORY_GRID):
                        bits = 2
                        if condition in ("full", "swapped"):
                            bits = (2.2 + 0.2 * scale[ex.uid] if swap else 1.6) - 2 * effect * scale[ex.uid]
                        row = dict(
                            **meta,
                            source=source,
                            uid=ex.uid,
                            condition=condition,
                            dataset_hash=digest if swap else original_hash,
                            target_hash=_hash(ex.target),
                            prompt_hash=_hash(ex.prompts[condition]),
                            prompt_tokens=1 if condition == "64k" else 2,
                            n_bytes=2,
                            n_tokens=1,
                            distance=None,
                            needles=None,
                            greedy_exact=None,
                            bits=bits,
                            size=size,
                            stage="ctx262k",
                            qk=1.48,
                            log_scaling_n_floor=16384,
                            log_scaling_alpha=0.2,
                            log_scaling_power=1.0,
                        )
                        stream.write(json.dumps(row) + "\n")

    for size in ("d768", "d1024") if sensitivity else ("d768",):
        matched = FRACTIONAL_MATCHED[size]
        steps = fractional_steps(size, split=True)
        n = FRACTIONAL_TARGETS[size]
        save(size, f"65matched-u{n // 2}", {"checkpoint": endpoint(matched, steps[2]).path}, 0)
        base = tuple(endpoint(matched, u) for u in fractional_steps(size, split=False))
        save(size, f"65matchedmean-u{n}", TemporalMean(base).metadata(), 0)
        for mode, pilot, effect in (("aligned", FRACTIONAL_SPLIT[size], 0.02), ("cut", FRACTIONAL_CUT[size], 0)):
            version = "different" if mismatch and mode == "cut" else "good"
            sources = [endpoint(matched, u, version) for u in steps[:3]] + [endpoint(pilot, steps[3])]
            save(size, f"262x16split{mode}mean-u{n}", TemporalMean(tuple(sources)).metadata(), effect)
    return Panel(original, original_hash)


def test_identity_checks_and_exclusion_keep_partner_together(tmp_path):
    p = _panel_files(tmp_path)
    trials = [("d768", k) for k in ("handoff", "full", "cut")]
    sizes = {}
    skip = overlap_digest(p.sha256, "c")
    x = _panel(tmp_path, tmp_path, "project262", p, trials, {}, {}, sizes, skip, max_bridge_bytes=0)
    assert sizes["project262"] == 2
    np.testing.assert_allclose(x[:, 0], [[1, 0.8, 1.2], [1, 0.78, 1.18], [1, 0.8, 1.2]])
    np.testing.assert_allclose(x[1, :, 1] - x[2, :, 1], -0.02)


def test_rejects_replaced_shared_weights_even_if_each_mean_has_a_valid_digest(tmp_path):
    p = _panel_files(tmp_path, mismatch=True)
    with pytest.raises(ValueError, match="Inconsistent source manifest"):
        _panel(tmp_path, tmp_path, "project262", p, [("d768", "full"), ("d768", "cut")], {}, {}, {}, None)


def test_bridge_sensitivity_filters_donors_and_recipient_but_preserves_ordinary_contrasts(tmp_path, capsys, monkeypatch):
    tags = ("crossbooks262", "project262", "newbooks262", "fresh262")
    for tag in tags:
        panel = _panel_files(tmp_path, tag=tag, sensitivity=True)
        monkeypatch.setitem(PANELS, tag, (PANELS[tag][0], panel.sha256))

    def report(*args):
        main(["--recipient", "d1024", "--root", str(tmp_path), "--corpus-dir", str(tmp_path), *args])
        return json.loads(capsys.readouterr().out)

    limit = ("--max-bridge-bytes", "4096")
    original = report("--verify")
    assert original["sizes"] == {tag: 7 for tag in tags[:2]}
    assert "max_bridge_bytes" not in original and "pairs_only" not in original
    # Two members of one pair have effect .02, the other pair and trio have .06.
    all_gain = 0.02 * 17 / 7
    assert original["results"]["book_code"]["effect"]["gain"]["value"] == pytest.approx(all_gain)
    assert original["contrasts"]["full_minus_cut"]["delta"]["book_code"]["G64"]["value"] == pytest.approx(all_gain)
    for extra in ((), ("--fresh",)):
        forecast = report(*limit, *extra)
        result = report(*limit, *extra, "--verify")
        assert result["sizes"] == {tag: 2 for tag in (tags if extra else tags[:2])}
        assert result["pairs_only"] and result["max_bridge_bytes"] == 4096
        assert "contrasts" not in result and result["full_panel_contrasts"] == original["contrasts"]
        assert result["slopes"]["book"]["value"] == pytest.approx(0.1)
        pooled = result["results"]["book_code"]
        assert pooled["prediction"] == forecast["results"]["book_code"]["prediction"]
        assert pooled["prediction"]["cost"]["value"] == pytest.approx(0.02)
        assert pooled["effect"]["gain"]["high"] == pytest.approx(0.02)

    with pytest.raises(ValueError, match="crossbooks262"):
        report("--max-bridge-bytes", "4095")
