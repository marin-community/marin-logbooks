# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import pytest

from .direct_transfer import Panel
from .normalized_transfer import CHILD, RUNS
from .odds_replication import evaluate
from .odds_transfer import PILOTS
from .testing_policy import ordinary_panel
from .train import PUBLISHED_PREFIX


@pytest.fixture
def archive(tmp_path):
    panels, templates = [], {}
    # The original corpus also has 32K prompts, but only three views are scored.
    caps = {cap: [1] for cap in ("4k", "16k", "32k", "full")}
    for tag, source, scale in (("newbooks65", "book", 1), ("fresh65", "code", 3)):
        directory = tmp_path / tag
        directory.mkdir()
        raw, corpus = ordinary_panel(directory, [(source, "a", "x" * scale, caps), (source, "b", "éx" * scale, caps)])
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        templates[tag] = [r for r in rows if r["condition"] != "32k"]
        panels.append(Panel(corpus, rows[0]["dataset_hash"]))

    def write(weight, step):
        pilot = RUNS["d2048"] if weight == 16 else PILOTS["d2048", weight]
        for tag, rows in templates.items():
            path = tmp_path / f"cg169-l{tag}-d2048-65x{weight}gd4k-u{step}-a.jsonl"
            scale = 1 if tag == "newbooks65" else 3
            with path.open("w") as output:
                for row in reversed(rows) if weight == 16 else rows:
                    first = row["uid"] == "a"
                    shift = {
                        (16, 2048): (0.0001 * scale, 0.00074 if first else 0.00014, -0.0001 * scale),
                        (16, 1536): (-0.0003, 0, 0.0003),
                        (16, 1850): (0.00015, 0.0006, 0.0004),
                        (8, 2048): (0, 0, 0),
                        (4, 2048): (0.0001, 0, -0.0008),
                    }[weight, step]
                    change = shift[("4k", "16k", "full").index(row["condition"])]
                    item = dict(
                        row,
                        bits=row["n_bytes"] * ((0.9 if first else 0.5) + change),
                        size="d2048",
                        checkpoint=f"{PUBLISHED_PREFIX}/grug/{pilot}/2026.12.23/checkpoints/step-{220788 + step}",
                        stage="ctx65k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1.0,
                    )
                    del item["token_bits"]
                    output.write(json.dumps(item) + "\n")
        return path

    for step in (1536, 1850, 2048):
        write(16, step)
    return panels, write


def test_fixed_stops_pool_bytes_within_sources_and_add_a_paired_16k_guard(tmp_path, archive):
    panels, write = archive
    write(8, 2048)
    results = {(r.domain, r.update_16x): r for r in evaluate(tmp_path, *panels, reference=8)}
    assert {step for (_, step), row in results.items() if row.primary} == {2048}
    for source, scale in (("book", 1), ("code", 3), ("book_code", 2)):
        primary = results[source, 2048]
        assert primary.passed and primary.passed_with_16k
        assert primary.joint_pass_fraction == 1
        assert {k: v.value for k, v in primary.difference.items()} == pytest.approx(
            {"4k": 0.0001 * scale, "full": -0.0001 * scale, "G4": 0.0002 * scale, "16k": 0.00029}
        )
        assert primary.difference["G4"].low == pytest.approx(primary.difference["G4"].high)
        # A single source fails only on two draws of a. The equal-source average
        # fails if one source draws a twice and the other at least once.
        expected = 11 / 16 if source == "book_code" else 3 / 4
        assert primary.joint_pass_fraction_with_16k == pytest.approx(expected, abs=0.03)
        early = results[source, 1536]
        assert early.difference["G4"].value == pytest.approx(-0.0006)
        assert not early.passed and early.joint_pass_fraction == 0
        late = results[source, 1850]
        assert late.passed and not late.passed_with_16k and late.joint_pass_fraction_with_16k == 0


def test_four_times_endpoint_does_not_use_any_eight_times_file(tmp_path, archive):
    panels, write = archive
    write(4, 2048)
    rows = list(evaluate(tmp_path, *panels, reference=4))
    primary = next(r for r in rows if r.domain == "book_code" and r.primary)
    assert primary.difference["full"].value == pytest.approx(0.0006)
    assert not primary.passed
    wrong, code = panels
    with pytest.raises(ValueError, match="corpus digest"):
        list(evaluate(tmp_path, replace(wrong, sha256=code.sha256), code, reference=4))


def test_validate_raw_lineage_attention_and_every_exploratory_target(tmp_path, archive):
    panels, write = archive
    ref = write(8, 2048)
    original = ref.read_text()
    for old, new in (
        (PILOTS["d2048", 8], PILOTS["d2048", 4]),
        ('"n_tokens": 1', '"n_tokens": 2'),
        ("step-222836", "step-222835"),
    ):
        ref.write_text(original.replace(old, new))
        with pytest.raises(ValueError):
            list(evaluate(tmp_path, *panels, reference=8))
    ref.write_text(original)
    path = write(16, 1536)
    for key, value in (("qk", 1.66), ("prompt_hash", "changed"), ("target_hash", "other")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        next(row for row in rows if row["condition"] == "16k")[key] = value
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with pytest.raises(ValueError):
            list(evaluate(tmp_path, *panels, reference=8))
        write(16, 1536)
    path.write_text(path.read_text().replace(RUNS["d2048"], CHILD))
    with pytest.raises(ValueError, match="pilot"):
        list(evaluate(tmp_path, *panels, reference=8))
