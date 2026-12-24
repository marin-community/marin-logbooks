# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .direct_transfer import Panel
from .long_transfer import EXTENSIONS
from .normalized_transfer import RUNS
from .odds_transfer import PILOTS
from .order_effect import ORDER_HASHES, compare
from .testing_policy import ordinary_panel
from .train import PUBLISHED_PREFIX

HANDOFF = {"d768": 11420, "d1024": 30552, "d1536": 90767}


@pytest.fixture
def panels(tmp_path):
    inputs, templates = [], {}
    for tag, sources in (("p65", ("book", "code")), ("lcrossbooks65", ("book",)), ("lproject65", ("code",))):
        directory = tmp_path / tag
        directory.mkdir()
        caps = ("4k", "8k", "16k", "32k", "full") if tag == "p65" else ("4k", "16k", "full")
        docs = [(s, str(n), ("é" if s == "code" else "x") * n, {c: [1] for c in caps}) for s in sources for n in (1, 3)]
        path, corpus = ordinary_panel(directory, docs)
        templates[tag] = [json.loads(line) for line in path.read_text().splitlines()]
        inputs.append(Panel(corpus, templates[tag][0]["dataset_hash"]))

    def save(size, t, arm, pilot, deltas, *, anchored=False):
        for tag, rows in templates.items():
            path = tmp_path / f"cg169-{tag}-{size}-65x{arm}-u{t}-a.jsonl"
            with path.open("w") as out:
                for row in reversed(rows) if arm != "16gd4k" else rows:
                    code = row["source"] == "code"
                    large = row["uid"] == "3"
                    # Code has twice as many bytes and twice the effect. The
                    # source multipliers after pooling must be 1 and 2.
                    scale = (2 if code else 1) * (0.9 if large else 1.3)
                    delta = dict(zip(("4k", "16k", "full"), deltas, strict=True)).get(row["condition"], 0.5)
                    base = 1.0 + 0.2 * (tag == "p65") + 0.04 * large + 0.1 * code
                    record = dict(
                        row,
                        size=size,
                        stage="ctx65k",
                        checkpoint=f"{PUBLISHED_PREFIX}/grug/{pilot}/2026.12.23/checkpoints/step-{HANDOFF[size] + t}",
                        qk=1.3 if anchored else 1.48,
                        log_scaling_n_floor=4608 if anchored else 16384,
                        log_scaling_alpha=0.17105210486051683 if anchored else 0.2,
                        log_scaling_power=1.0,
                        bits=row["n_bytes"] * (base + scale * delta),
                    )
                    out.write(json.dumps(record) + "\n")
        return path

    return inputs, save


@pytest.mark.parametrize(("size", "origin"), list(ORDER_HASHES))
def test_matched_order_reversal_with_unequal_documents_and_domain_sizes(tmp_path, panels, size, origin):
    inputs, save = panels
    target = 2 * origin
    parent = EXTENSIONS[size] if target > 768 else RUNS[size]
    base = f"cg169-{size}-65k-x16-{target}-direct4k-growing" + ("-n4cp4" if size == "d1536" else "")
    long_hash, short_hash = ORDER_HASHES[size, origin]
    save(size, target, "16gd4k", parent, (0, 0, 0))
    save(size, target, f"16gd4klf{origin}", f"{base}-long-first-from{origin}-{long_hash}", (0.001, 0.003, -0.002))
    save(size, target, f"16gd4ksf{origin}", f"{base}-short-first-from{origin}-{short_hash}", (-0.001, -0.002, -0.004))
    rows = {(r.panel, r.domain): r for r in compare(tmp_path, *inputs, size, origin, "order")}
    for panel in ("development", "fresh"):
        pooled = rows[panel, "book_code"]
        assert pooled.levels["standard"]["full"].value == pytest.approx(1.28 if panel == "development" else 1.08)
        assert rows[panel, "book"].effects["long_minus_standard"]["full"].value == pytest.approx(-0.002)
        assert rows[panel, "code"].effects["short_minus_standard"]["4k"].value == pytest.approx(-0.002)
        change = pooled.effects["long_minus_short"]
        assert change["16k"].value == pytest.approx(0.0075)
        assert change["4k"].value == pytest.approx(0.003)
        assert change["full"].low > 0
        assert (change["G4"].low, change["G4"].high) == pytest.approx((0, 0), abs=1e-14)


def _crossed(save, size):
    growing = RUNS[size]
    anchored = PILOTS[size, "anchored"]
    save(size, 256, "16gd4k", growing, (0, 0, 0))
    save(size, 256, "16ad4k", anchored, (0.003, -0.001, -0.005), anchored=True)
    save(size, 256, "16ad4kqg", anchored, (0.001, -0.002, -0.004))
    return save(size, 256, "16gd4kqa", growing, (-0.002, 0.001, 0.002), anchored=True)


@pytest.mark.parametrize("size", ["d768", "d1024"])
def test_crossed_attention_separates_training_and_scoring_changes_with_shared_resamples(tmp_path, panels, size):
    inputs, save = panels
    _crossed(save, size)
    rows = {(r.panel, r.domain): r for r in compare(tmp_path, *inputs, size, 128, "attention")}
    for panel in ("development", "fresh"):
        effects = rows[panel, "book_code"].effects
        assert effects["both_minus_standard"]["full"].value == pytest.approx(-0.0075)
        assert effects["train_at_growing_score"]["full"].value == pytest.approx(-0.006)
        assert effects["train_at_anchored_score"]["full"].value == pytest.approx(-0.0105)
        assert effects["score_at_growing_train"]["4k"].value == pytest.approx(-0.003)
        assert effects["score_at_anchored_train"]["4k"].value == pytest.approx(0.003)
        assert effects["interaction"]["G4"].value == pytest.approx(0.0105)
        effect = effects["interaction"]["16k"]
        assert (effect.low, effect.high) == pytest.approx((0, 0), abs=1e-14)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("f72c2318", "11111111"),
        ("step-11676", "step-11675"),
        ('"qk": 1.3', '"qk": 1.48'),
        ('"n_tokens": 1', '"n_tokens": 3'),
        ('"prompt_hash": "', '"prompt_hash": "changed'),
    ],
)
def test_crossed_scores_reject_wrong_weights_attention_or_unpaired_views(tmp_path, panels, old, new):
    inputs, save = panels
    path = _crossed(save, "d768")
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        list(compare(tmp_path, *inputs, "d768", 128, "attention"))
