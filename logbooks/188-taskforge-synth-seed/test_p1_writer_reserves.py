# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from types import SimpleNamespace

import p1_1405_writer_reserves as writer
import pytest
from rigging.filesystem.storage_path import StoragePath


def test_early_canary_snapshot_must_appear_in_the_pilot_roster(tmp_path):
    path = StoragePath(str(tmp_path / "receipt.json"))
    path.write_text(json.dumps({
        "family": "frontierscience-research",
        "items": [{"final_digest": "screened"}],
    }))

    with pytest.raises(ValueError, match="accepted roster"):
        writer.verify_published_canary(path, "frontierscience-research", {"other"})
    writer.verify_published_canary(path, "frontierscience-research", {"screened"})


def test_native_drafts_withdrawn_before_grading_still_reserve_their_seed(tmp_path):
    family = "longbench-v2"
    wave = tmp_path / f"p1/fresh-v11/direct-materialization/{family}/canary"
    sample = wave / f"writer/{family}/rendered-sample.json"
    sample.parent.mkdir(parents=True)
    sample.write_text(json.dumps([{"seed_id": "withdrawn-document"}]))

    assert writer.used_sources(StoragePath(str(tmp_path)), family) == {"withdrawn-document"}


@pytest.mark.parametrize("resume_staged", (False, True))
def test_interrupted_writer_resumes_the_frozen_proposals(tmp_path, monkeypatch, resume_staged):
    family = "livecodebench"
    wave = tmp_path / f"p1/fresh-v11/reauthor/refill-1405/{family}-scale-r5"
    sample = wave / f"writer/{family}/sample.json"
    sample.parent.mkdir(parents=True)
    rows = [{"proposal": "screened-proposal-one"}, {"proposal": "screened-proposal-two"}]
    sample.write_text(json.dumps({"sample": rows}))
    arguments = ["writer", str(tmp_path), family, "5", "--scale", "--canary=4"]
    if resume_staged:
        arguments.append("--resume-staged")
    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.setattr(writer, "get_job_info", lambda: SimpleNamespace(attempt_id=int(not resume_staged)))
    received = []

    def validate(root, actual_family, run, rendered, *, resume, retry, modes):
        received.append((str(run), actual_family, rendered, resume, retry, modes))

    monkeypatch.setattr(writer, "validate", validate)
    writer.main()

    assert received == [(str(wave), family, rows, False, True, None)]
    assert json.loads(sample.read_text()) == {"sample": rows}
