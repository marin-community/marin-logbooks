# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from . import joint_quality
from .corpus import TOKENIZER_REVISION, Example
from .direct_262 import DIRECT_END, PILOTS
from .direct_transfer import Panel
from .handoff_mean import HandoffMean, Scope
from .interpolate import Endpoint
from .long_agents import write_panel
from .matched_continuation import DIRECT_65K
from .mean_262 import WINDOWS
from .mrcr_replication import QWEN, QWEN_REVISION
from .pool_audit import overlap_digest
from .prefix_swap import _hash
from .relative_gain import _curve, compare, main
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import conditional_row


def _fixture(root, target, *, panel="cross", caps=joint_quality.CAPS):
    name, start = DIRECT_65K["d2048"]
    mean = TemporalMean(
        tuple(
            Endpoint(_checkpoint(f"grug/{PILOTS['d2048'] if t <= 128 else DIRECT_END}", start + t), f"m{t}", "params")
            for t in WINDOWS["d2048", target]
        )
    )
    native = dict(
        size="d2048",
        stage="ctx262k",
        tokenizer_revision=TOKENIZER_REVISION,
        qk=1.48,
        log_scaling_n_floor=16384,
        log_scaling_alpha=0.2,
        log_scaling_power=1.0,
    )
    panels, paths = {}, []
    for tag in GROUPS[panel]:
        source = PANELS[tag][0]
        book = source == "book"
        corpus = root / f"m169-{tag}-v1.jsonl.gz"
        prompts = {cap: f"history {cap}" for cap in (*caps, "full")}
        docs = [
            Example(source, "a", prompts, "ab" if book else "abcdefgh"),
            Example(source, "b", prompts, "écho!" if book else "ijklmnop"),
        ]
        digest = write_panel(corpus, docs)
        panels[tag] = Panel(corpus, digest)
        files = (
            root / f"cg169-cond{tag}-d2048-65dir-tok.jsonl",
            root / f"cg169-cond{tag}-d2048-262x16dirmean-u{target}-tok.jsonl",
            root / f"cg169-{tag}-q2b-tok.jsonl",
        )
        paths.append((corpus, *files))
        identities = (
            dict(**native, checkpoint=_checkpoint(name, start)),
            dict(**native, **mean.metadata()),
            dict(size="2B", stage="qwen", checkpoint=f"{QWEN}@{QWEN_REVISION}"),
        )
        for arm, path in enumerate(files):
            with path.open("w") as out:
                for ex in reversed(docs) if arm == 1 else docs:
                    short = (1.5 if ex.uid == "a" else 3.5) if book else 1.0
                    if arm == 2 and book:
                        short *= 2
                    for cap in prompts:
                        row = conditional_row(ex, "4k")
                        row["conditional"]["temperature"] = 16
                        if arm == 2:
                            del row["conditional"]
                        if cap == "full":
                            loss = short * (0.75 if book else 0.25 if arm == 2 else 0.5)
                            if arm == 1:
                                loss -= 0.05
                        else:
                            loss = short * {"4k": 1.2, "16k": 1.1, "32k": 1.05, "64k": 1, "128k": 0.95}[cap]
                            if not book and arm == 1 and cap == "16k" and ex.uid == "a":
                                loss += 0.0016
                        n = 2 if arm == 2 else 3
                        bits = row["n_bytes"] * loss
                        row.update(
                            **identities[arm],
                            dataset_hash=digest,
                            condition=cap,
                            prompt_hash=_hash(ex.prompts[cap]),
                            bits=bits,
                            first_bits=bits / n,
                            n_tokens=n,
                            token_bits=[bits / n] * n,
                        )
                        out.write(json.dumps(row) + "\n")
    return panels, paths


def _boost(root, paths, scope=Scope.BOOST_GLOBAL):
    parent, step = DIRECT_65K["d2048"]
    handoff = Endpoint(_checkpoint(parent, step), "parent", "params")
    for _, _, path, _ in paths:
        rows = list(map(json.loads, path.read_text().splitlines()))
        uniform = TemporalMean(tuple(Endpoint(**r) for r in rows[0]["temporal_sources"]))
        metadata = HandoffMean(handoff, uniform, scope).metadata()
        name = path.name.replace("cg169-cond", "cg169-").replace("dirmean", "haboost").replace("-tok.", "-a.")
        with (root / name).open("w") as out:
            for row in rows:
                for key in ("tokenizer_revision", "token_bits", "conditional"):
                    del row[key]
                if row["condition"] == "full":
                    row["bits"] -= 0.05 * row["n_bytes"]
                    row["first_bits"] = row["bits"] / row["n_tokens"]
                out.write(json.dumps(dict(row, **metadata)) + "\n")


def test_symmetric_accounting_uses_pooled_byte_losses_before_ratios_and_matches_joint_quality(tmp_path):
    panels, paths = _fixture(tmp_path, 512)
    result = compare(tmp_path, panels, 512)
    quality = joint_quality.compare(paths)
    books, code, pooled = (result.outcomes[s] for s in ("book", "code", "book_code"))
    assert (books.target_bytes, code.target_bytes, pooled.documents) == (8, 16, 4)
    # Book short BPB is (1.5*2 + 3.5*6)/8 = 3, with double that for Qwen.
    book = books.caps["64k"]["qwen_minus_parent"]
    assert book["short_loss_term"].value == pytest.approx(0.75)
    assert book["relative_gain_term"].value == pytest.approx(0)
    project = code.caps["64k"]["qwen_minus_parent"]
    assert project["short_loss_term"].value == pytest.approx(0)
    assert project["relative_gain_term"].value == pytest.approx(0.25)

    levels = pooled.caps["64k"]
    assert levels["parent"]["S"].value == pytest.approx(2)
    assert levels["parent"]["R"].value == pytest.approx(0.625 / 2)
    assert levels["qwen"]["R"].value == pytest.approx(1.125 / 3.5)
    gap = levels["qwen_minus_parent"]
    assert gap["G"].value == pytest.approx(0.5)
    assert gap["short_loss_term"].value == pytest.approx(1.5 * (1.125 / 3.5 + 0.625 / 2) / 2)
    assert gap["relative_gain_term"].value == pytest.approx(2.75 * (1.125 / 3.5 - 0.625 / 2))
    # Both models see the same sampled book mixture. The interval endpoints correspond
    # to drawing the long document twice or the short one twice.
    assert gap["R"].low == pytest.approx(0.5 / 8 - 0.25 / 4.5)
    assert gap["R"].high == pytest.approx(0.5 / 4 - 0.25 / 2.5)
    for source, outcome in result.outcomes.items():
        baseline = quality.outcomes[source]
        assert outcome.joint == baseline.joint
        assert outcome.fraction_closed == baseline.fraction_closed
        assert outcome.positive_gap_fraction == baseline.positive_gap_fraction
        assert outcome.caps["64k"]["qwen_minus_parent"]["G"] == baseline.initial_gap
        assert outcome.caps["64k"]["qwen_minus_treatment"]["G"] == baseline.remaining_gap
        for cap in ("4k", "16k", "32k", "64k", "128k"):
            for name in ("qwen_minus_parent", "qwen_minus_treatment", "treatment_minus_parent"):
                delta = outcome.caps[cap][name]
                assert delta["G"].value == pytest.approx(
                    delta["short_loss_term"].value + delta["relative_gain_term"].value
                )
    assert pooled.guard_16k.passed and not code.guard_16k.passed
    assert not result.both_sources_16k.passed and 0.2 < result.both_sources_16k.pass_fraction < 0.3
    assert result.both_sources == quality.both_sources


@pytest.mark.parametrize(("target", "panel"), [(512, "cross"), (1024, "fresh"), (1833, "fresh")])
def test_boost_uses_aggregate_bits_and_paired_gap_denominators(tmp_path, target, panel):
    panels, paths = _fixture(tmp_path, target, panel=panel)
    _boost(tmp_path, paths)
    result = compare(tmp_path, panels, target, boost=True)
    pooled = result.outcomes["book_code"]
    assert pooled.full["treatment_minus_parent"].value == pytest.approx(-0.1)
    assert pooled.fraction_closed is not None
    absolute = pooled.fraction_closed
    assert (absolute.value, absolute.low, absolute.high) == pytest.approx((0.2, 0.1 / 0.5625, 0.1 / 0.3125))
    relative = pooled.relative_fraction_closed
    assert relative is not None
    assert (relative.value, relative.low, relative.high) == pytest.approx((5.6, 3.2, 6.4))
    # On books the absolute gap is positive, but both models gain 25% of short BPB.
    assert result.outcomes["book"].fraction_closed is not None
    assert result.outcomes["book"].relative_fraction_closed is None
    assert not result.both_sources.passed
    if panel == "cross":
        skip = overlap_digest(panels["project262"].sha256, "a")
        filtered = compare(tmp_path, panels, target, boost=True, exclude_overlap=skip)
        assert filtered.both_sources.passed and filtered.outcomes["code"].documents == 1


def test_boost_rejects_unboosted_sources_and_mismatched_manifests(tmp_path):
    panels, paths = _fixture(tmp_path, 512)
    _boost(tmp_path, paths, Scope.PRESERVE_GLOBAL)
    with pytest.raises(ValueError, match="scope"):
        compare(tmp_path, panels, 512, boost=True)
    _boost(tmp_path, paths)
    file = tmp_path / "cg169-project262-d2048-262x16haboost-u512-a.jsonl"
    rows = list(map(json.loads, file.read_text().splitlines()))
    rows[-1]["global_displacement"] = 1.25
    file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="handoff mean metadata"):
        compare(tmp_path, panels, 512, boost=True)


def test_relative_ratio_requires_a_positive_gap_even_on_draws_tied_on_one_book(tmp_path):
    panels, paths = _fixture(tmp_path, 512)
    _boost(tmp_path, paths)
    qwen = paths[0][-1]
    rows = list(map(json.loads, qwen.read_text().splitlines()))
    for row in rows:
        if row["uid"] == "a" and row["condition"] == "full":
            row["bits"] /= 2
            row["first_bits"] /= 2
            row["token_bits"] = [x / 2 for x in row["token_bits"]]
    qwen.write_text("".join(json.dumps(row) + "\n" for row in rows))
    book = compare(tmp_path, panels, 512, boost=True).outcomes["book"]
    assert book.caps["64k"]["qwen_minus_parent"]["R"].value > 0
    assert 0 < book.relative_positive_gap_fraction < 1
    assert book.relative_fraction_closed is None and book.fraction_closed is not None


def test_exclusion_removes_one_project_across_models_after_validation(tmp_path, monkeypatch, capsys):
    panels, paths = _fixture(tmp_path, 1024, caps=("4k", "16k", "64k"))
    for tag, panel in panels.items():
        monkeypatch.setitem(PANELS, tag, (PANELS[tag][0], panel.sha256))
    skip = overlap_digest(panels["project262"].sha256, "a")
    main(
        [
            "--panel",
            "cross",
            "--target",
            "1024",
            "--exclude-overlap",
            skip,
            "--root",
            str(tmp_path),
            "--corpus-dir",
            str(tmp_path),
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["both_sources_16k"]["passed"] and report["both_sources"]["passed"]
    assert report["outcomes"]["code"]["target_bytes"] == 8
    assert report["outcomes"]["book_code"]["documents"] == 3
    assert set(report["outcomes"]["code"]["caps"]) == {"4k", "16k", "64k"}
    qwen = paths[1][3]
    rows = list(map(json.loads, qwen.read_text().splitlines()))
    rows[0]["prompt_hash"] = "changed"
    qwen.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        compare(tmp_path, panels, 1024, exclude_overlap=skip)


def test_fresh_requires_the_exact_late_window_and_qwen_pin(tmp_path):
    panels, paths = _fixture(tmp_path, 1833, panel="fresh")
    result = compare(tmp_path, panels, 1833)
    assert result.mean_window == (256, 512, 1024, 1833)
    with pytest.raises(ValueError, match="Only cross"):
        compare(tmp_path, panels, 1833, exclude_overlap="abc")
    for _, _, _, qwen in paths:
        qwen.write_text(qwen.read_text().replace(QWEN_REVISION, "a" * 40))
    with pytest.raises(ValueError, match="pinned Qwen"):
        compare(tmp_path, panels, 1833)
    for _, _, mean, qwen in paths:
        qwen.write_text(qwen.read_text().replace("a" * 40, QWEN_REVISION))
        mean.write_text(mean.read_text().replace("m1833", "different"))
    with pytest.raises(ValueError, match="temporal_mean"):
        compare(tmp_path, panels, 1833)


def test_zero_short_denominator_in_one_draw_cannot_be_silently_dropped():
    short = np.ones((4, 3))
    short[-1, 1] = 0
    with pytest.raises(ValueError, match="positive short"):
        _curve(short, np.full_like(short, 0.5))
