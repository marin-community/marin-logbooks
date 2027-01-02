# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from hashlib import sha256

import pytest
from marin.datakit.decon_keys import text_stream
from p1_livecodebench_reserve import source_rows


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
