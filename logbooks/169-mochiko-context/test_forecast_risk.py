# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .budget_scorecard import ARMS, PARENTS, PILOTS
from .corpus import Example
from .forecast_risk import scorecard
from .long_agents import write_panel
from .prefix_swap import _hash
from .schedule_end import ENDPOINTS

# Changes over 128 to 256 and 256 to 512, in thousandths of a bit per byte.
CHANGES = {"d512": (0, 0), "d768": (1, 2), "d1024": (6, 1), "d1536": (8, -2), "d2048": (-4, 6)}


@pytest.fixture
def panel(tmp_path):
    prompts = {"4k": "recent", "full": "earlier recent"}
    docs = [Example(s, str(n), prompts, "a" * n) for s, n in (("book", 1), ("book", 3), ("code", 9))]
    corpus = tmp_path / "panel.gz"
    digest = write_panel(corpus, docs)
    children = {parent: child for child, parent in PARENTS.items()}
    children[PILOTS["d1536", "4"]] = "cg169-d1536-65k-x4-1024-n4cp1-from128-21875b89"
    children[PILOTS["d1536", "16"]] = "cg169-d1536-65k-x16-1024-n4cp1-from128-4e41a03b"

    def save(size, arm="4", shock=0.0):
        parent = PILOTS[size, arm]
        start = {"d512": 5083, "d768": 14769, "d1024": 39512, "d1536": 117386, "d2048": 222836}[size]
        tag = arm.replace("4", "4f") if size == "d512" else arm
        one, two = CHANGES[size]
        for t in (8, 32, 64, 128, 256, 512):
            if size == "d512" and t > 128:
                continue
            run = parent if t <= 128 else children.get(parent, parent)
            if size == "d768" and t == 512:
                run = ENDPOINTS[size, arm]
            path = tmp_path / f"cg169-p65-{size}-65x{tag}-u{t}-a.jsonl"
            with path.open("w") as out:
                for doc in docs:
                    gain = 0.1
                    if t >= 128 and size != "d2048":
                        gain += 0.010
                        # d768's first change is .010 overall but .001 on draws
                        # containing only the short book and .013 on the long one.
                        if size == "d768" and doc.source == "book":
                            gain += -0.018 if doc.uid == "1" else 0.006
                    if t >= 256:
                        gain += (one + (two if t == 512 else 0)) * (ARMS.index(arm) + 1) / 1000 + shock
                        if size == "d1024":
                            gain += 0.02 if doc.source == "book" else -0.02
                    for cap, prompt in prompts.items():
                        n = len(doc.target)
                        row = dict(
                            size=size,
                            stage="ctx65k",
                            checkpoint=f"root/{run}/version/checkpoints/step-{start + t}",
                            dataset_hash=digest,
                            source=doc.source,
                            uid=doc.uid,
                            target_hash=_hash(doc.target),
                            prompt_hash=_hash(prompt),
                            condition=cap,
                            n_tokens=n,
                            n_bytes=n,
                            bits=n * (1 if cap == "4k" else 1 - gain),
                            greedy_exact=None,
                            needles=None,
                            distance=None,
                        )
                        if arm.endswith("g"):
                            row.update(qk=1.48, log_scaling_n_floor=16384, log_scaling_alpha=0.2, log_scaling_power=1.0)
                        out.write(json.dumps(row) + "\n")

    for size in CHANGES:
        save(size)
    return corpus, save


def test_deleting_a_width_rebuilds_donors_and_separates_long_horizons(tmp_path, panel):
    corpus, _ = panel
    one, two = scorecard(tmp_path, corpus)
    donor = one.methods["increment"]
    # Absolute errors by target width are (5,1), (2,3), (12,8).
    assert (donor.mae.value, donor.mae.low, donor.mae.high) == pytest.approx([0.031 / 6] * 3)
    assert donor.delete_width_mae == pytest.approx({"d1024": 0.031 / 4, "d1536": 0.021 / 4, "d2048": 0.011 / 4})
    assert two.methods["increment"].mae.value == pytest.approx(0.003)
    assert two.methods["hold"].mae.value == pytest.approx(0.005)
    assert two.methods["increment"].minus["hold"].high == pytest.approx(-0.002)
    # A flat d2048 prefix predicts zero change under inverse root.
    final = next(f for f in one.folds if f.width == "d2048" and f.origin == 128)
    assert final.test_mae["shrink"] == pytest.approx(0.004 + 0.008 / 3)
    assert final.test_mae["blend"] == pytest.approx(0.008)


def test_rule_selection_uses_only_smaller_widths_and_past_intervals_per_draw(tmp_path, panel):
    corpus, save = panel
    before = scorecard(tmp_path, corpus)[0]
    first = before.folds[0]
    assert first.selected == "increment"
    assert 0.7 < first.selection_fraction["increment"] < 0.8
    assert before.methods["selected"].mae.low < before.methods["selected"].mae.high
    # Perturbing the smallest test outcome also perturbs the next donor.
    # Both choices must remain frozen because both origins are at 128.
    save("d1024", shock=0.1)
    after = scorecard(tmp_path, corpus)[0]
    for a, b in zip(before.folds[:4:2], after.folds[:4:2], strict=True):
        assert a.selection_fraction == b.selection_fraction
        assert a.prior_mae == b.prior_mae
        assert a.test_mae["increment"] != pytest.approx(b.test_mae["increment"])
    # At 256, d1024's own outcome is still barred from selection, but now
    # informs the rule for d1536. Dropping d1024 should erase all its effects.
    assert before.folds[1].prior_mae == after.folds[1].prior_mae
    assert before.folds[3].prior_mae < after.folds[3].prior_mae
    assert before.methods["selected"].delete_width_mae["d1024"] == after.methods["selected"].delete_width_mae["d1024"]


def test_factorial_weights_arms_within_width_and_only_reads_requested_horizon(tmp_path, panel):
    corpus, save = panel
    for size in ("d512", "d768", "d1024", "d2048"):
        for arm in ARMS[1:]:
            save(size, arm)
    (tmp_path / "cg169-p65-d2048-65x4-u512-a.jsonl").write_text("sealed")
    (summary,) = scorecard(tmp_path, corpus, design="factorial", through=256)
    assert [(r.donor, r.width) for r in summary.folds] == [("d768", "d1024"), ("d1024", "d2048")]
    # The edges miss by 5 and 10 millibits on arm 4. Four arms scale these errors by 1,2,3,4.
    assert summary.methods["increment"].mae.value == pytest.approx(0.0075 * 2.5)
    with pytest.raises(ValueError, match="Incomplete d1536"):
        scorecard(tmp_path, corpus, design="pair", through=256)
    save("d1536", "16")
    (pair,) = scorecard(tmp_path, corpus, design="pair", through=256)
    # The paired design restores d1536 as donor to d2048 and averages
    # arm multipliers 1 and 3 at every width.
    assert pair.methods["increment"].mae.value == pytest.approx((0.005 + 0.002 + 0.012) * 2 / 3)
