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
from .pool_audit import overlap_digest
from .prefix_swap import _hash, _key, _manifest, blocks
from .split_plan import FRACTIONAL_CUT, FRACTIONAL_MATCHED, FRACTIONAL_SPLIT, fractional_steps
from .switch_history import _panel, _project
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


def _panel_files(root: Path, *, mismatch=False) -> Panel:
    tag = "project262"
    size = "d768"
    docs = [Example("code", c, {"64k": "z", "full": c + "z"}, "ø") for c in "abcd"]
    lengths = {_key(ex): 1 for ex in docs}
    pairs = list(blocks(docs, lengths))
    for first, second in pairs:
        first.prompts["swapped"] = second.prompts["full"]
        second.prompts["swapped"] = first.prompts["full"]
    plan = _manifest(pairs, "64k", lengths)
    (root / f"m169-{tag}-pairs64.json").write_text(json.dumps(plan))
    digest = write_panel(root / f"m169-{tag}-m64-marin.jsonl.gz", docs)
    matched = FRACTIONAL_MATCHED[size]
    steps = fractional_steps(size, split=True)

    def endpoint(pilot, u, version="good"):
        checkpoint = f"s3://marin-us-east-02a/marin/grug/{pilot}/2026.12.23/checkpoints/step-{u}"
        return Endpoint(checkpoint, f"version-{version}-{u}", "master_params")

    def save(label, meta, effect):
        for swap in (False, True):
            path = root / f"cg169-{'m64' if swap else ''}{tag}-{size}-{label}-a.jsonl"
            with path.open("w") as stream:
                for ex in reversed(docs) if swap else docs:
                    for condition in (("swapped",) if swap else ("full", "64k")):
                        bits = 2 if condition == "64k" else (2.4 if swap else 1.6) - 2 * effect
                        row = dict(
                            **meta,
                            source="code",
                            uid=ex.uid,
                            condition=condition,
                            dataset_hash=digest if swap else "original",
                            target_hash=_hash(ex.target),
                            prompt_hash=_hash(ex.prompts[condition]),
                            prompt_tokens=1 if condition == "64k" else 2,
                            n_bytes=2,
                            n_tokens=1,
                            bits=bits,
                            size=size,
                            stage="ctx262k",
                            qk=1.48,
                            log_scaling_n_floor=16384,
                            log_scaling_alpha=0.2,
                            log_scaling_power=1.0,
                        )
                        stream.write(json.dumps(row) + "\n")

    save("65matched-u8", {"checkpoint": endpoint(matched, steps[2]).path}, 0)
    for mode, pilot, effect in (("aligned", FRACTIONAL_SPLIT[size], 0.02), ("cut", FRACTIONAL_CUT[size], 0)):
        version = "different" if mismatch and mode == "cut" else "good"
        sources = [endpoint(matched, u, version) for u in steps[:3]] + [endpoint(pilot, steps[3])]
        save(f"262x16split{mode}mean-u16", TemporalMean(tuple(sources)).metadata(), effect)
    return Panel(root / "unused", "original")


def test_identity_checks_and_exclusion_keep_partner_together(tmp_path):
    p = _panel_files(tmp_path)
    trials = [("d768", k) for k in ("handoff", "full", "cut")]
    sizes = {}
    x = _panel(tmp_path, tmp_path, "project262", p, trials, {}, {}, sizes, overlap_digest("original", "c"))
    assert sizes["project262"] == 2
    np.testing.assert_allclose(x[:, 0], [[1, 0.8, 1.2], [1, 0.78, 1.18], [1, 0.8, 1.2]])
    np.testing.assert_allclose(x[1, :, 1] - x[2, :, 1], -0.02)


def test_rejects_replaced_shared_weights_even_if_each_mean_has_a_valid_digest(tmp_path):
    p = _panel_files(tmp_path, mismatch=True)
    with pytest.raises(ValueError, match="Inconsistent source manifest"):
        _panel(tmp_path, tmp_path, "project262", p, [("d768", "full"), ("d768", "cut")], {}, {}, {}, None)
