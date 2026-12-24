# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .corpus import TOKENIZER_REVISION
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_stop import _observations
from .long_transfer import EXTENSIONS, _path
from .mean_stop import evaluate
from .normalized_transfer import CHILD, RUNS
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import PUBLISHED_PREFIX


def _checkpoint(step):
    run = RUNS["d2048"] if step <= 2048 else CHILD if step <= 4096 else EXTENSIONS["d2048"]
    return f"{PUBLISHED_PREFIX}/grug/{run}/2026.12.23/checkpoints/step-{220788 + step}"


@pytest.fixture
def scores(tmp_path):
    panels, templates = [], {}
    for tag, sources in (("p65", ("book", "code")), ("crossbooks65", ("book",)), ("project65", ("code",))):
        directory = tmp_path / tag
        directory.mkdir()
        docs = [(s, str(i), text, {"4k": [1], "full": [1]}) for s in sources for i, text in enumerate(("x", "é!"))]
        path, corpus = ordinary_panel(directory, docs)
        templates[tag] = [json.loads(line) for line in path.read_text().splitlines()]
        panels.append(Panel(corpus, templates[tag][0]["dataset_hash"]))

    def save(step, *, mean=False, other_code=False):
        for tag, rows in templates.items():
            if mean:
                stem = tag if tag == "p65" else "l" + tag
                path = tmp_path / f"cg169-{stem}-d2048-65x16gd4kmean-u{step}-a.jsonl"
                digest = "other" if other_code and tag == "project65" else "source"
                sources = tuple(
                    Endpoint(_checkpoint(t), f"{digest}{t}", "master_params") for t in range(step - 768, step + 1, 256)
                )
                metadata = TemporalMean(sources).metadata()
            else:
                path = _path(tmp_path, tag, "d2048", step)
                metadata = {"checkpoint": _checkpoint(step)}
                if tag != "p65":
                    metadata.update(tokenizer_revision=TOKENIZER_REVISION, conditional={"delta_bits": {"primary": 99}})
            with path.open("w") as stream:
                for row in reversed(rows) if mean or step == 4608 else rows:
                    n = row["n_bytes"]
                    if mean:
                        short, full = (-0.0002, -0.00035) if step == 5120 else (-0.0006, -0.001)
                        factor = 2 if row["source"] == "code" else 1
                    else:
                        short = {5120: 0.0008, 5632: -0.0008}.get(step, 0)
                        full = (0.00072 if n == 1 else 0.00036) if step == 4608 else 0
                        factor = 1
                    bits = n * (0.7 + n * 0.1 + factor * (short if row["condition"] == "4k" else full))
                    item = dict(
                        row,
                        size="d2048",
                        stage="ctx65k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1.0,
                        bits=bits,
                        token_bits=[bits],
                        **metadata,
                    )
                    stream.write(json.dumps(item) + "\n")

    for step in (512, 4096, *range(4352, 6145, 256)):
        save(step)
    return panels, save


def test_raw_stops_match_long_stop_draws_and_apply_joint_loss_and_gain_limits(tmp_path, scores):
    panels, _ = scores
    rows = list(evaluate(tmp_path, *panels))
    raw = _observations(tmp_path, *panels, "d2048", (4096, 4608, 5120, 5632, 6144))
    for panel, curve in raw.items():
        pooled = {r.stop: r for r in rows if r.panel == panel and r.domain == "book_code"}
        first = pooled[4608]
        assert first.passed
        assert first.token_ratio == pytest.approx(6144 / 4608)
        assert first.delta["full"].value == pytest.approx(0.00045)
        assert first.delta["G4"].low == pytest.approx(-0.00072)
        assert first.pass_fraction == float(((curve[1:, 1, 1] - curve[1:, -1, 1]) <= 0.0005).mean())
        # One-byte targets must not be drawn twice in either source.
        assert first.pass_fraction == pytest.approx(0.75**2, abs=0.03)
        assert pooled[5120].delta["G4"].value > 0 and not pooled[5120].passed
        assert pooled[5632].delta["4k"].value < 0 and not pooled[5632].passed


def test_means_are_revealed_incrementally_and_each_uses_the_requested_reference(tmp_path, scores):
    panels, save = scores

    def comparisons(mode):
        return {
            (r.panel, r.domain, r.stop, r.candidate, r.reference): r for r in evaluate(tmp_path, *panels, through=mode)
        }

    raw = comparisons("raw")
    save(5120, mean=True)
    early = comparisons("early")
    save(6144, mean=True)
    both = comparisons("both")
    assert raw.items() <= early.items() <= both.items()
    for panel in ("development", "fresh"):
        for source, factor in (("book", 1), ("code", 2), ("book_code", 1.5)):
            vs_raw = early[panel, source, 5120, "mean", "raw"]
            assert vs_raw.passed and vs_raw.pass_fraction == 1
            assert vs_raw.delta["full"].high == pytest.approx(-factor * 0.00035)
            vs_mean = both[panel, source, 5120, "mean", "mean"]
            assert not vs_mean.passed and vs_mean.pass_fraction == 0
            assert vs_mean.delta["full"].value == pytest.approx(factor * 0.00065)
            late = both[panel, source, 6144, "mean", "raw"]
            assert late.token_ratio == 1
            assert late.delta["G4"].low == pytest.approx(factor * 0.0004)


def test_rejects_self_consistent_but_different_mean_across_panels(tmp_path, scores):
    panels, save = scores
    save(5120, mean=True, other_code=True)
    with pytest.raises(ValueError, match="Changed temporal mean"):
        list(evaluate(tmp_path, *panels, through="early"))
