# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .direct_transfer import Panel
from .fresh_stop import evaluate
from .interpolate import Endpoint
from .long_transfer import EXTENSIONS
from .mean_stop import Comparison
from .mrcr_replication import QWEN, QWEN_REVISION
from .temporal_mean import TemporalMean
from .testing_policy import conditional_panel
from .train import PUBLISHED_PREFIX


def _checkpoint(step):
    return f"{PUBLISHED_PREFIX}/grug/{EXTENSIONS['d2048']}/2026.12.23/checkpoints/step-{220788 + step}"


@pytest.fixture
def archive(tmp_path):
    panels, templates = [], {}
    for tag, source in (("newbooks65", "book"), ("fresh65", "code")):
        corpus, standard, _ = conditional_panel(tmp_path, source)
        templates[tag] = [json.loads(s) for s in standard.read_text().splitlines()]
        panels.append(Panel(corpus, templates[tag][0]["dataset_hash"]))

    def save(step, *, averaged=False, changed_code=False):
        for tag, rows in templates.items():
            suffix = "mean" if averaged else ""
            path = tmp_path / f"cg169-cond{tag}-d2048-65x16gd4k{suffix}-u{step}-tok.jsonl"
            if averaged:
                prefix = "different" if changed_code and tag == "fresh65" else "metadata"
                sources = tuple(
                    Endpoint(_checkpoint(t), f"{prefix}{t}", "master_params") for t in range(step - 768, step + 1, 256)
                )
                metadata = TemporalMean(sources).metadata()
            else:
                metadata = {"checkpoint": _checkpoint(step)}
            with path.open("w") as stream:
                for row in reversed(rows) if step == 4608 or averaged else rows:
                    n = row["n_bytes"]
                    if averaged:
                        short, full = (-0.0001, -0.0003) if step == 5120 else (-0.0005, -0.0009)
                        scale = 2 if tag == "fresh65" else 1
                    else:
                        scale = 1
                        short = {5120: 0.0008, 5632: -0.0006}.get(step, 0.0)
                        full = {3: 0.0008, 7: 0.0002, 20: 0.00038}[n] if step == 4608 else 0.0
                    extra = n * scale * (short if row["condition"] == "4k" else full)
                    first, *rest = row["token_bits"]
                    item = dict(
                        row,
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.20,
                        log_scaling_power=1.0,
                        bits=row["bits"] + extra,
                        token_bits=[first + extra, *rest],
                        first_bits=first + extra,
                        **metadata,
                    )
                    stream.write(json.dumps(item) + "\n")
        return path

    def qwen():
        for tag, rows in templates.items():
            path = tmp_path / f"cg169-{tag}-q2b-tok.jsonl"
            with path.open("w") as stream:
                for row in reversed(rows):
                    # Identical text, two Qwen target tokens instead of three Marin tokens.
                    extra = row["n_bytes"] * (0.02 if row["condition"] == "4k" else 0.01)
                    total = row["bits"] + extra
                    item = dict(row, checkpoint=f"{QWEN}@{QWEN_REVISION}", stage="qwen", size="2B")
                    del item["conditional"], item["tokenizer_revision"]
                    item.update(n_tokens=2, bits=total, first_bits=1.0, token_bits=[1.0, total - 1.0])
                    stream.write(json.dumps(item) + "\n")
        return path

    for step in (4608, 5120, 5632, 6144):
        save(step)
    return panels, save, qwen


def test_frozen_native_stops_pair_by_document_and_reveal_only_the_requested_means(tmp_path, archive):
    panels, save, _ = archive

    def read(through):
        return {(r.domain, r.stop, r.candidate, r.reference): r for r in evaluate(tmp_path, *panels, through=through)}

    raw = read("raw")
    save(5120, averaged=True)
    early = read("early")
    save(6144, averaged=True)
    both = read("both")
    assert raw.items() <= early.items() <= both.items()
    first = raw["book_code", 4608, "raw", "raw"]
    assert first.passed and first.delta["full"].value == pytest.approx(0.00038)
    # Only drawing the three-byte book twice breaches the equal-source limit.
    assert first.delta["G4"].low == pytest.approx(-0.00059)
    assert first.pass_fraction == pytest.approx(0.75, abs=0.03)
    assert not raw["book", 5120, "raw", "raw"].passed
    assert not raw["code", 5632, "raw", "raw"].passed
    for domain, scale in (("book", 1), ("code", 2), ("book_code", 1.5)):
        vs_raw = early[domain, 5120, "mean", "raw"]
        assert vs_raw.passed and vs_raw.pass_fraction == 1
        assert vs_raw.delta["G4"].value == pytest.approx(0.0002 * scale)
        vs_mean = both[domain, 5120, "mean", "mean"]
        assert not vs_mean.passed and vs_mean.pass_fraction == 0
        assert vs_mean.delta["full"].high == pytest.approx(0.0006 * scale)
        assert both[domain, 6144, "mean", "raw"].delta["4k"].low == pytest.approx(-0.0005 * scale)


def test_optional_qwen_rows_share_target_bytes_and_leave_stop_statistics_fixed(tmp_path, archive):
    panels, save, qwen = archive
    for step in (5120, 6144):
        save(step, averaged=True)
    baseline = list(evaluate(tmp_path, *panels, through="both"))
    path = qwen()
    result = list(evaluate(tmp_path, *panels, through="both", qwen=True))
    assert [r for r in result if isinstance(r, Comparison)] == baseline
    rows = {(r.stop, r.candidate): r for r in result if r.reference == "qwen_2b" and r.domain == "book_code"}
    assert rows[6144, "raw"].delta["4k"].value == pytest.approx(-0.02)
    assert rows[5120, "mean"].delta["full"].value == pytest.approx(-0.01045)
    assert rows[6144, "mean"].delta["G4"].low == pytest.approx(-0.0094)
    path.write_text(path.read_text().replace(QWEN_REVISION, "a" * 40))
    with pytest.raises(ValueError, match="Qwen checkpoint"):
        list(evaluate(tmp_path, *panels, qwen=True))


@pytest.mark.parametrize("field", ["token_bits", "prompt_hash", "temperature", "checkpoint"])
def test_native_scores_require_exact_pilot_tokens_and_all_four_histories(tmp_path, archive, field):
    panels, save, _ = archive
    path = save(5632)
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    item = next(r for r in rows if r["condition"] == "32k")
    if field == "temperature":
        item["conditional"]["temperature"] = 8
    elif field == "token_bits":
        item[field][0] += 0.01
    elif field == "checkpoint":
        for row in rows:
            row["checkpoint"] = _checkpoint(5120)
    else:
        item[field] = "other prompt"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError):
        list(evaluate(tmp_path, *panels))


def test_mean_fingerprint_must_match_across_sources(tmp_path, archive):
    panels, save, _ = archive
    save(5120, averaged=True, changed_code=True)
    with pytest.raises(ValueError, match="Changed temporal mean"):
        list(evaluate(tmp_path, *panels, through="early"))
