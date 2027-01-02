# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from hashlib import sha256

import p1_livecodebench_reserve as reserve
import pytest
from marin.datakit.decon_keys import text_stream
from p1_livecodebench_reserve import source_rows
from rigging.filesystem.storage_path import StoragePath


def test_coding_reserve_verifies_the_source_and_skips_prior_prompt_identities(tmp_path, monkeypatch):
    artifact = tmp_path / "pinned.parquet"
    artifact.write_bytes(b"original archive")
    entry = {
        "id": "pinned-source",
        "final_tasks_uri": str(artifact),
        "final_tasks_sha256": sha256(artifact.read_bytes()).hexdigest(),
    }
    previous = "Given several integers, return their sum as an integer."
    fresh = "Given a sorted sequence of integers, return its middle element."
    monkeypatch.setattr("p1_livecodebench_reserve.task_rows", lambda _: iter([
        {"id": "old", "_atlas": {"prompt": previous}},
        {"id": "first-fresh", "_atlas": {"prompt": fresh}},
        {"id": "duplicate", "_atlas": {"prompt": fresh}},
    ]))
    excluded = {sha256(text_stream(previous).encode()).hexdigest()}
    rows = list(source_rows(entry, {"license": "mit"}, excluded))
    assert [(row["task_id"], row["source_row"], row["text"]) for row in rows] == [("first-fresh", 1, fresh)]
    artifact.write_bytes(b"changed archive")
    with pytest.raises(ValueError, match="artifact changed"):
        list(source_rows(entry, {"license": "mit"}, excluded))


def test_new_coding_draw_uses_only_requested_pins_and_reserves_every_prior_candidate(tmp_path, monkeypatch):
    root = StoragePath(str(tmp_path))
    source = "TaskTrove:laion__codeforces-v3"
    manifest, atlas, output = (root / name for name in ("original.json", "atlas.json", "next"))
    archive = root / "archive"
    previous = root / "previous"
    evidence = {
        "source_id": source, "source_uri": "fixture-archive", "source_url": "https://example.org/archive",
        "source_revision": "fixture-release", "license": "cc-by-4.0", "license_receipt": "fixture-license",
        "family": reserve.FAMILY, "category": source, "id": "archived", "seed_id": "archived",
        "text": "A previously archived coding task.",
    }
    reserve.write(archive / "seed-screen-input.json", [evidence])
    reserve.write(previous / "seed-screen-input.json", [
        {**evidence, "id": "used-draw", "seed_id": "used-draw", "text": "A coding seed from the previous draw."},
    ])
    reserve.write(manifest, {"qualification": {"eval_decontamination_receipt": str(archive / "receipt.json")}})
    reserve.write(atlas, {"sources": [
        {"id": "unused-source"},
        {"id": source, "status": "Available", "final_tasks_uri": "fixture-archive", "final_tasks_sha256": "sha"},
    ]})
    reserve.write(output / "seed-retrieval-tfidf.json", {})
    monkeypatch.setattr(reserve, "qualified_seed_rows", lambda *_: [
        {"seed_id": "initial", "seed_qualification": {"sha256": "initial-manifest"}},
    ])

    def pinned_rows(entry, fields, excluded):
        assert entry["id"] == source
        assert fields["license"] == "cc-by-4.0"
        assert excluded == {"archived", "used-draw", "initial"}
        yield {**evidence, "id": "new", "seed_id": "new", "text": "The independent coding case for a fresh draw."}

    monkeypatch.setattr(reserve, "source_rows", pinned_rows)
    monkeypatch.setattr(reserve, "retrieval", lambda *_, **__: None)
    monkeypatch.setattr(reserve, "prepare_pairs", lambda *_: None)

    reserve.prepare(manifest, atlas, output, root / "refs", 1, source_ids=(source,), reserved_draws=(previous,))

    [row] = json.loads((output / "seed-screen-input.json").read_bytes())
    assert row["seed_id"] == "new"
    receipt = json.loads((output / "source-draw.json").read_bytes())
    assert receipt["reserved_draws"] == {
        str(previous / "seed-screen-input.json"): sha256((previous / "seed-screen-input.json").read_bytes()).hexdigest(),
    }
