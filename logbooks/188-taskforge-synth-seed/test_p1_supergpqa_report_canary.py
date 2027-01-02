# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check that the scoped report replay preserves unrelated workpieces."""

import json
from types import SimpleNamespace

import pytest
from p1_supergpqa_report_canary import REPLAY_FAMILIES, WAVE, choose_held
from rigging.filesystem.storage_path import StoragePath


@pytest.mark.parametrize("family", REPLAY_FAMILIES)
def test_remaining_replay_preserves_primary_and_unrelated_checkpoints(tmp_path, monkeypatch, family):
    run = StoragePath(str(tmp_path))
    proposals = [f"inputs/{family}/{rank}.proposal.json" for rank in range(5)]
    cohort = f"{WAVE}-{family}-deepseek-01"
    manifest = run / "driver-inputs" / cohort / "sample.json"
    manifest.write_text(json.dumps({
        "sample": [{"rank": rank, "proposal": proposal} for rank, proposal in enumerate(proposals)]
    }))
    paths = [run / cohort / family / str(rank) / "workpiece.json" for rank in range(5)]
    for rank, path in enumerate(paths):
        path.write_bytes(str(rank).encode())

    def piece(data):
        rank = int(data)
        reasons = ["grade kept repeating after feedback"] if rank != 3 else ["judge returned no valid SCORE"]
        return SimpleNamespace(
            terminal="accepted" if rank == 4 else "held",
            submission=SimpleNamespace(digest=f"digest-{rank}"),
            evidence_for=lambda _: SimpleNamespace(adversary=[SimpleNamespace(reasons=reasons)]),
        )

    monkeypatch.setattr("p1_supergpqa_report_canary.WORKPIECE", SimpleNamespace(validate_json=piece))
    groups = {(family, "deepseek", None): proposals}

    selected = choose_held(run, groups, one_per_cohort=False, excluded={str(paths[0])})

    assert [entry["rank"] for entry in selected] == [1, 2]
    assert [entry["original_digest"] for entry in selected] == ["digest-1", "digest-2"]
    score_holds = choose_held(run, groups, one_per_cohort=False, excluded=set(), reason_text="no valid SCORE")
    assert [entry["rank"] for entry in score_holds] == [3]
